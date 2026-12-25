"""A first run gets its physics tables before it takes a card, says so, and never starts a download again.

The breakage (gpuwm 3.0.19, first 3 km run): freezeH2O.dat (243 MiB) was fetched from inside the kernel
pre-warm, the terminal said "compiling GPU kernels", go stopped the pre-warm 30 s into the forecast
stage with the download part way, and the forecast began the download again from byte 0.
"""
from __future__ import annotations

import bz2
import hashlib
import http.server
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time

import pytest

from woof import go_cli, preparation_assets, table_assets, tables
from woof.core.thompson_contract import TableAsset

_REAL_STAGE_TABLES = getattr(preparation_assets, "stage_tables_for_run", None)
CHUNK = 32 * 1024 * 1024
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def origin():
    """A ranged server that holds back every chunk after the first until ``release`` is set."""
    objects, asked, release = {}, [], threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(objects[self.path])))
            self.end_headers()

        def do_GET(self):
            body = objects[self.path]
            span = self.headers.get("Range")
            first, last = 0, len(body) - 1
            if span:
                a, b = span[6:].split("-")
                first, last = int(a), min(int(b) if b else last, last)
            asked.append((first, last))
            if first >= CHUNK:
                release.wait(60)
            try:
                self.send_response(206 if span else 200)
                if span:
                    self.send_header("Content-Range", f"bytes {first}-{last}/{len(body)}")
                self.send_header("Content-Length", str(last - first + 1))
                self.end_headers()
                self.wfile.write(body[first:last + 1])
            except OSError:
                pass

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", objects, asked, release
    release.set()
    server.shutdown()
    server.server_close()


def _need_rw_fetch():
    from woof.rustwx_fetch import find_fetch_bin
    if find_fetch_bin() is None:
        pytest.skip("rw_fetch is not built here")


@pytest.mark.skipif(os.name != "posix", reason="stops a process group")
@pytest.mark.parametrize("compressed", [False, True])
def test_a_stopped_table_download_goes_on_where_it_stopped(tmp_path, origin, compressed):
    _need_rw_fetch()
    base, objects, asked, release = origin
    raw = os.urandom(CHUNK * 2 + 4096)
    sent = bz2.compress(raw, 1) if compressed else raw
    assert len(sent) > 2 * CHUNK
    objects["/t"] = sent
    asset = TableAsset("t.dat", len(raw), hashlib.sha256(raw).hexdigest())
    pin = (len(sent), hashlib.sha256(sent).hexdigest()) if compressed else None
    call = (f"table_assets._fetch_asset_from_url(Path({str(tmp_path)!r}), "
            f"TableAsset({asset.filename!r}, {asset.bytes}, {asset.sha256!r}), {base + '/t'!r}, "
            f"compression={'bz2' if compressed else None!r}, encoded_pin={pin!r})")
    child = subprocess.Popen(
        [sys.executable, "-c", "from pathlib import Path; from woof import table_assets; "
         "from woof.core.thompson_contract import TableAsset; " + call],
        cwd=ROOT, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(600):
            state = [p for p in tmp_path.glob(".t.dat.fetch-partial-*.rwpart.json")]
            if state and re.search(r'"done":\s*\[0', state[0].read_text()):
                break
            assert child.poll() is None, "the download ended before it could be stopped"
            time.sleep(.1)
        else:
            pytest.fail("the first chunk never arrived")
    finally:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait(10)
    assert not (tmp_path / "t.dat").exists()
    asked.clear()
    release.set()
    table_assets._fetch_asset_from_url(tmp_path, asset, base + "/t", compression="bz2" if compressed else None,
                                       encoded_pin=pin)
    assert (tmp_path / "t.dat").read_bytes() == raw
    body = [span for span in asked if span != (0, 0)]  # (0, 0) asks for the length
    assert body and all(first >= CHUNK for first, _last in body), asked
    assert not list(tmp_path.glob(".*fetch-partial*"))


def test_a_table_the_host_compressed_again_is_still_taken(tmp_path, origin):
    """The table's own pin decides; a different compressed file of the same table is not refused."""
    _need_rw_fetch()
    base, objects, _asked, _release = origin
    raw = b"coefficients" * 1000
    objects["/t"] = bz2.compress(raw, 9)
    asset = TableAsset("t.dat", len(raw), hashlib.sha256(raw).hexdigest())
    other = bz2.compress(raw + b"x", 1)
    table_assets._fetch_asset_from_url(tmp_path, asset, base + "/t", compression="bz2",
                                       encoded_pin=(len(other), hashlib.sha256(other).hexdigest()))
    assert (tmp_path / "t.dat").read_bytes() == raw


@pytest.fixture
def no_tables(tmp_path, monkeypatch):
    """A machine whose table folders are empty, with the real staging door back in place."""
    monkeypatch.setattr(preparation_assets, "stage_tables_for_run", _REAL_STAGE_TABLES, raising=False)
    monkeypatch.setenv("WOOF_THOMPSON_TABLE_ROOT", str(tmp_path / "classic"))
    monkeypatch.setenv("WOOF_THOMPSON_FORK_TABLE_ROOT", str(tmp_path / "fork"))
    return tmp_path


def test_the_door_names_the_tables_and_their_size_and_gets_them(no_tables, monkeypatch):
    said, asked = [], []
    monkeypatch.setattr(tables, "_ensure_for_load", lambda families, fetch=True: asked.append(families))
    config = {"mp_physics": 28, "thompson_version": "wrf_39_noaa"}
    assert preparation_assets.stage_tables_for_run(config, say=said.append) is None
    assert asked == [("thompson-fork",)] and len(said) == 1
    assert "freezeH2O.dat" in said[0] and " MB on disk, once" in said[0]
    assert preparation_assets.stage_tables_for_run({"mp_physics": 6}, say=said.append) is None
    assert len(asked) == 1 and len(said) == 1


def test_a_failed_table_download_refuses_with_its_reason(no_tables, monkeypatch):
    def fail(families, fetch=True):
        raise table_assets.TableAssetError("freezeH2O.dat: could not fetch https://host/x: timed out")
    monkeypatch.setattr(tables, "_ensure_for_load", fail)
    refusal = preparation_assets.stage_tables_for_run({"mp_physics": 8}, say=lambda line: None)
    assert "could not fetch https://host/x" in refusal and "goes on where it stopped" in refusal


def test_a_moving_download_keeps_the_pre_warm_alive(tmp_path, monkeypatch, capsys):
    """go stopped the child at its bound although it was downloading what the forecast needs next."""
    monkeypatch.setattr(go_cli, "_KERNEL_PREWARM_WAIT_S", .01)
    moving = iter(["freezeH2O.dat", "freezeH2O.dat", None])
    monkeypatch.setattr(table_assets, "transfer_moving", lambda: next(moving))

    class Child:
        def wait(self, timeout):
            raise subprocess.TimeoutExpired("prewarm", timeout)
    with pytest.raises(subprocess.TimeoutExpired):
        go_cli._wait_for_prewarm(Child())
    assert next(moving, "all asked") == "all asked"
    assert capsys.readouterr().out.count("waiting for freezeH2O.dat") == 1


def test_a_moving_download_is_seen_by_its_partial_file(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    folder = tmp_path / ".woof" / "tables" / "thompson"
    folder.mkdir(parents=True)
    partial = folder / ".freezeH2O.dat.fetch-partial-0123456789abcdef.rwpart"
    partial.write_bytes(b"x")
    assert table_assets.transfer_moving() == "freezeH2O.dat"
    old = time.time() - 600
    os.utime(partial, (old, old))
    assert table_assets.transfer_moving() is None


def test_go_gets_the_tables_before_its_run_folder(tmp_path, monkeypatch, capsys):
    from woof import runplan
    from woof.cli import main
    from test_go_chain import _staged_geog_tree
    from test_go_prepare_only import _hrrr_config

    seen = []

    def stage(experiment, *, say):
        seen.append((bool(experiment.domains), (tmp_path / "out").exists()))
        return "the physics tables this forecast reads could not be put in place: no network"
    monkeypatch.setattr(preparation_assets, "stage_tables_for_run", stage, raising=False)
    monkeypatch.setattr(go_cli, "_require_forecast_device", lambda: None)
    monkeypatch.setattr(go_cli.capabilities, "require_for_command", lambda *a, **k: None)
    monkeypatch.setattr(go_cli, "render_extra_missing", lambda: None)
    monkeypatch.setattr(runplan, "execute_plan",
                        lambda *a, **k: pytest.fail("the run started without its tables"))
    geog = _staged_geog_tree(tmp_path / "geog")
    rc = main(["go", str(_hrrr_config(tmp_path)), "--geog-root", str(geog), "--products", "none",
               "--no-memory-gate", "--outdir", str(tmp_path / "out")])
    assert rc != 0 and seen == [(True, False)]
    assert "could not be put in place" in capsys.readouterr().err
