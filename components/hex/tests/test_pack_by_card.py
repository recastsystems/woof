"""What a new install downloads of the prebuilt kernels: its own card's, with a line on how it goes, once.

THE BREAKAGES (woof hex 0.7.13): the first run fetched the kernels of four kinds of card (235 MB) to run on one, said
nothing while they came, and began again from the first byte after a dropped connection; ``woof hex fetch-assets``
fetched all six packs, 1.4 GB.
"""
from __future__ import annotations

import hashlib
import http.server
import json
from pathlib import Path
import threading

import pytest

from woof.hex import assets, pinned_fetch
from woof.hex.cuda_backend import aot

CARDS = ("sm_89", "sm_90", "sm_100", "sm_120")


class _Server(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.files, self.seen, self.cut = {}, [], []


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_GET(self):
        server, name = self.server, self.path.rsplit("/", 1)[-1]
        body, wanted = server.files.get(name), self.headers.get("Range")
        server.seen.append((name, wanted))
        if body is None:
            self.send_error(404)
            return
        start = int(wanted.removeprefix("bytes=").rstrip("-")) if wanted else 0
        self.send_response(206 if wanted else 200)
        if wanted:
            self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
        self.send_header("Content-Length", str(len(body) - start))
        self.send_header("Connection", "close")
        self.end_headers()
        stop = server.cut.pop(0) if server.cut else len(body)
        self.wfile.write(body[start:stop])          # a cut answer ends short of its Content-Length
        self.close_connection = True


@pytest.fixture
def release(tmp_path, monkeypatch):
    """A pack of four cards pinned from a release folder, as tools/build_kernel_packs.py pins it, on a local server."""
    from woof.hex.kernel_pack import write
    folder, manifest = tmp_path / "release", tmp_path / "pins.json"
    identity = {"nvrtc": [12, 9], "nvrtc_library_sha256": "f" * 64, "cupy": "14.2.0", "cupy_package": "c",
                "nvrtc_package": "nvidia-cuda-nvrtc-cu12==12.9.86", "cache_key": "k", "use_ptx": False,
                "use_pch": False, "debug": "0"}
    rows = [{"module_key": f"m{n}", "arch": card, "source_sha256": aot.source_hash(f"m{n}"), "options": [],
             "cubin_sha256": "0" * 64, "text": hashlib.sha256(f"{card}{n}".encode()).hexdigest() * 40}
            for card in CARDS for n in range(3)]
    write(folder / "kernel-pack-cuda12.json", identity, rows)
    assert assets.main(["pin", "--from", str(folder), "--output", str(manifest), "--tag", "test"]) == 0
    monkeypatch.setattr(assets, "PINS", manifest)
    for name, value in (("_VERIFIED", set()), ("_ATTEMPTS", {})):
        monkeypatch.setattr(assets, name, value)
    for name, value in (("_WARNED", set()), ("_PACKS", {}), ("_PACK_BUILT", {})):
        monkeypatch.setattr(aot, name, value)
    monkeypatch.setattr(assets, "checkout_asset", lambda name: None)
    monkeypatch.setattr(pinned_fetch, "_sleep", lambda seconds: None)
    monkeypatch.setenv("WOOF_HEX_PREP_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv(assets.SYSTEM_ENV, "")
    for key in (assets.FROM_ENV, assets.FIRST_USE_ENV, "WOOF_HEX_AOT_PACK", "WOOF_HEX_AOT"):
        monkeypatch.delenv(key, raising=False)
    server = _Server()
    server.files.update({path.name: path.read_bytes() for path in folder.glob("*.json")})
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv(assets.URL_ENV, f"http://127.0.0.1:{server.server_port}")
    yield server, folder, identity, manifest
    server.shutdown()
    server.server_close()


def _card(monkeypatch, *cards):
    monkeypatch.setattr(assets, "card_architecture", lambda: cards[0] if cards else None)
    monkeypatch.setattr("woof.hex.cards.installed_architectures", lambda: tuple(sorted(cards)))


def test_the_parts_are_the_pack_card_by_card(release):
    server, folder, identity, manifest = release
    row = json.loads(manifest.read_text())["assets"]["kernel-pack-cuda12.json"]
    whole = json.loads((folder / "kernel-pack-cuda12.json").read_text())
    assert set(row["parts"]) == set(CARDS)
    together = []
    for card, part in row["parts"].items():
        data = (folder / part["name"]).read_bytes()
        assert part["name"] == f"kernel-pack-cuda12.{card}.json"
        assert (part["bytes"], part["sha256"]) == (len(data), hashlib.sha256(data).hexdigest())
        document = json.loads(data)
        assert document["compiler"] == whole["compiler"] and {e["arguments"]["arch"] for e in document["entries"]} == {card}
        together += document["entries"]
    assert sorted(e["sha256"] for e in together) == sorted(e["sha256"] for e in whole["entries"])


def test_a_run_downloads_its_own_cards_kernels_only(release, monkeypatch):
    server, folder, identity, _ = release
    _card(monkeypatch, "sm_120")
    pack = aot.Pack(identity=identity)
    assert pack.reason is None and pack.select("m1", "m1", (), "sm_120")[0]["arch"] == "sm_120"
    assert [name for name, _ in server.seen] == ["kernel-pack-cuda12.sm_120.json"]
    # The machine's second kind of card brings its own file when it is asked for.
    assert pack.select("m1", "m1", (), "sm_89")[0]["arch"] == "sm_89"
    assert [name for name, _ in server.seen] == [f"kernel-pack-cuda12.{card}.json" for card in ("sm_120", "sm_89")]


def test_a_process_with_no_card_reads_the_file_of_the_card_it_is_asked_for(release, monkeypatch):
    server, folder, identity, _ = release
    _card(monkeypatch)
    pack = aot.Pack(identity=identity)
    assert pack.reason is None and not server.seen
    assert pack.holds("sm_90") and [name for name, _ in server.seen] == ["kernel-pack-cuda12.sm_90.json"]


def test_a_card_no_pack_was_built_for_downloads_nothing(release, monkeypatch, capsys):
    server, folder, identity, _ = release
    _card(monkeypatch, "sm_130")
    assert aot.Pack(identity=identity).reason == "pack_missing" and not server.seen
    said = capsys.readouterr().err
    assert "no prebuilt kernels for this card's sm_130" in said and "DEFECT" not in said


def test_a_whole_pack_on_the_machine_is_used_before_a_download(release, monkeypatch, tmp_path):
    server, folder, identity, _ = release
    monkeypatch.setenv(assets.SYSTEM_ENV, str(folder))
    _card(monkeypatch, "sm_120")
    assert aot.default_pack(identity, "sm_120") == folder / "kernel-pack-cuda12.json" and not server.seen


def test_a_dropped_connection_goes_on_from_where_it_stopped(release, monkeypatch):
    server, folder, identity, _ = release
    size = len(server.files["kernel-pack-cuda12.sm_120.json"])
    server.cut = [1000, 1500]
    path, reason = assets.resolve_pack(identity, "sm_120")
    assert reason is None and path.read_bytes() == server.files["kernel-pack-cuda12.sm_120.json"]
    assert [wanted for _, wanted in server.seen] == [None, "bytes=1000-", "bytes=1500-"] and size > 1500


def test_a_stopped_download_is_taken_up_by_the_next_run(release, monkeypatch, capsys):
    server, folder, identity, _ = release
    server.cut = [1000] * pinned_fetch.ATTEMPTS + [1000]
    path, reason = assets.resolve_pack(identity, "sm_120")
    assert path is None and "the part is kept" in reason
    server.cut, server.seen = [], []
    monkeypatch.setattr(assets, "_ATTEMPTS", {})
    path, reason = assets.resolve_pack(identity, "sm_120")
    assert reason is None and [wanted for _, wanted in server.seen] == ["bytes=1000-"]
    assert "from an earlier download" in capsys.readouterr().err
    assert not [found for found in (assets.cache_root() / "assets" / ".download").rglob("*.json")]


def test_kept_bytes_that_are_wrong_are_thrown_away(release, monkeypatch):
    server, folder, identity, manifest = release
    part = json.loads(manifest.read_text())["assets"]["kernel-pack-cuda12.json"]["parts"]["sm_120"]
    partial = assets.cache_root() / "assets" / ".download" / part["sha256"] / part["name"]
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b"x" * 1000)
    assert assets.resolve_pack(identity, "sm_120")[0] is None and not partial.exists()
    monkeypatch.setattr(assets, "_ATTEMPTS", {})
    assert assets.resolve_pack(identity, "sm_120")[1] is None


def test_fetch_assets_takes_the_pack_of_this_install_and_its_cards(release, monkeypatch, capsys):
    server, folder, identity, manifest = release
    pins = json.loads(manifest.read_text())
    pins["assets"]["kernel-pack-cuda13.json"] = {**pins["assets"]["kernel-pack-cuda12.json"], "select": {"nvrtc_major": 13},
                                                 "compiler": {**identity, "nvrtc": [13, 5]}, "parts": {}}
    manifest.write_text(json.dumps(pins))
    monkeypatch.setattr(aot, "compiler_identity", lambda: identity)
    _card(monkeypatch, "sm_120", "sm_89")
    assert assets.main(["fetch-assets"]) == 0
    assert sorted(name for name, _ in server.seen) == [f"kernel-pack-cuda12.{card}.json" for card in ("sm_120", "sm_89")]
    assert assets.main(["fetch-assets", "--list"]) == 0
    assert "staged for sm_120, sm_89" in capsys.readouterr().out


def test_fetch_assets_without_a_compiler_says_what_to_do(release, monkeypatch, capsys):
    def none():
        raise ModuleNotFoundError("No module named 'cupy'")
    monkeypatch.setattr(aot, "compiler_identity", none)
    assert assets.main(["fetch-assets"]) == 1
    said = capsys.readouterr().err
    assert "--all" in said and "recast-woof[gpu]" in said and not release[0].seen


def test_a_long_download_says_how_far_it_is(monkeypatch):
    now, said = [0.0], []
    monkeypatch.setattr(pinned_fetch, "_clock", lambda: now[0])
    progress = pinned_fetch.Progress("tables", 1_000_000_000, have=200_000_000, say=said.append, every=5)
    for _ in range(40):
        now[0] += 1
        progress.add(20_000_000)
    assert said[0] == "tables: 300 of 1,000 MB (30%), 20.0 MB/s, about 35 s left"
    assert len(said) == 7 and all(line.endswith("left") for line in said)
