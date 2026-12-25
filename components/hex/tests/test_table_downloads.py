"""The large physics tables of a first forecast: fetched before the card, side by side, said, and stored once.

THE BREAKAGES THESE HOLD OFF (woof hex 0.7.13): the first default globe downloaded about 3 GB of tables one file at a
time and named no size; a global forecast and then an hrrrv5 region downloaded the same 973 MB of TEMPO tables twice;
the first hrrrv5 forecast downloaded 999 MB while it held the card, after install steps that said the tables were in.
"""
from __future__ import annotations

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import json
import os
import threading
import time
from types import SimpleNamespace

import pytest

from woof.hex import doctor, forecast_door, table_store
from woof.hex.mpasphys import resources_build as rb, resources_fetch as rf


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def server():
    """Files by name, with ranges; keeps what was asked and how many answers ran at the same time."""
    files: dict[str, bytes] = {}
    state = SimpleNamespace(files=files, asked=[], now=0, most=0, wait=0.0)
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            name = self.path.rsplit("/", 1)[-1]
            data = files.get(name)
            if data is None:
                self.send_error(404)
                return
            with lock:
                state.asked.append(name)
                state.now += 1
                state.most = max(state.most, state.now)
            time.sleep(state.wait)
            asked = self.headers.get("Range")
            if asked:
                first, last = asked.split("=")[1].split("-")
                part = data[int(first):int(last) + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {first}-{int(first) + len(part) - 1}/{len(data)}")
            else:
                part = data
                self.send_response(200)
            self.send_header("Content-Length", str(len(part)))
            self.end_headers()
            self.wfile.write(part)
            with lock:
                state.now -= 1

        def log_message(self, *_):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{http.server_port}"
    yield state
    http.shutdown()


@pytest.fixture
def engine(server, monkeypatch, tmp_path):
    """woof's gfs_v17 manifest with small files: two tables and twelve aerosol months."""
    grf = pytest.importorskip("woof.core.gfs_radiation_fix")
    for name in ("WOOF_GFS_RADIATION_DATA", "WOOF_GFS_FIX_DIR", "WOOF_GFS_MERRA2_DIR", "WOOF_GFS_PHOTOCHEM_DIR",
                 "WOOF_GFS_RADIATION_URL_BASE", "WOOF_GFS_RADIATION_AUTO_FETCH", "WOOF_OFFLINE"):
        monkeypatch.delenv(name, raising=False)

    def entry(name, size, **more):
        data = os.urandom(size)
        server.files[name] = data
        return {"runtime_name": name, "aliases": [], "bytes": size, "sha256": _sha(data), "noaa_key": f"fix/{name}",
                "url": f"{server.url}/{name}", **more}
    manifest = {"radiation_files": [entry("lw.nc", 1000)], "photochem_files": [entry("ozone.f77", 500)],
                "merra2_files": [entry(f"merra2.m{month:02d}.nc", 40_000, month=month) for month in range(1, 13)]}
    folder = tmp_path / "gfs_v17"
    monkeypatch.setattr(grf, "load_radiation_fix_manifest", lambda *a, **k: manifest)
    monkeypatch.setattr(grf, "co2_by_year_entry", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(grf, "default_gfs_v17_cache_dir", lambda: folder)
    return SimpleNamespace(folder=folder, manifest=manifest, grf=grf)


def test_the_default_globes_tables_come_together_with_their_size_said_first(engine, server, monkeypatch):
    monkeypatch.setattr(rb, "FETCH_CHUNK_BYTES", 10_000)
    server.wait = 0.05
    lines: list[str] = []
    assert table_store.fetch_gfs_v17(2026, (12, 1), log=lines.append) == 81_500
    assert sorted(path.name for path in engine.folder.iterdir() if not path.name.startswith(".")) == [
        "lw.nc", "merra2.m01.nc", "merra2.m12.nc", "ozone.f77"]
    assert (engine.folder / "merra2.m12.nc").read_bytes() == server.files["merra2.m12.nc"]
    assert server.most > 1                                  # side by side
    assert "downloading 4 tables, 82 kB" in lines[0] and "80 kB of it is NASA's aerosol" in lines[0]
    server.asked.clear()
    assert table_store.fetch_gfs_v17(2026, (12, 1), log=lines.append) == 0
    assert server.asked == []                               # a second start asks for nothing


@pytest.mark.parametrize("name, value", [("WOOF_OFFLINE", "1"), ("WOOF_GFS_RADIATION_AUTO_FETCH", "0")])
def test_the_engines_own_switches_turn_the_download_off(engine, server, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    assert table_store.fetch_gfs_v17(2026, (1, 2)) == 0
    assert server.asked == []


def test_a_named_aerosol_folder_is_not_downloaded_over(engine, server, monkeypatch, tmp_path):
    held = tmp_path / "held"
    held.mkdir()
    (held / "merra2.m01.nc").write_bytes(b"x")
    monkeypatch.setenv("WOOF_GFS_MERRA2_DIR", str(held))
    assert [row["name"] for row in table_store.gfs_v17_wanted(2026, (1, 2))] == ["lw.nc", "ozone.f77", "merra2.m02.nc"]


def test_a_refused_download_leaves_the_engine_to_try(engine, server):
    del server.files["merra2.m01.nc"]
    lines: list[str] = []
    assert table_store.fetch_gfs_v17(2026, (1, 2), log=lines.append) == 0
    assert "the engine's own download is tried" in lines[-1]
    assert (engine.folder / "merra2.m02.nc").is_file()      # what came is kept


def test_a_start_fetches_through_it(engine, server, monkeypatch):
    from woof.hex import gfs_v17_start
    monkeypatch.setattr(engine.grf, "stage_gfs_v17_fix_files",
                        lambda **k: {"radiation": sorted(engine.folder.glob("*.nc")), "photochem": [], "merra2": []})
    staged = gfs_v17_start.stage_gfs_v17_fix_files("2026-12-20T12", log=lambda text: None)
    assert len(staged) == 3 and len(server.asked) == 4       # every file was here when the engine was asked


# ---------------------------------------------------------------- one copy of the TEMPO tables


@pytest.fixture
def tempo(monkeypatch, tmp_path):
    """woof's TEMPO assets with one small table; ``ensure`` stands for its own download."""
    assets = pytest.importorskip("woof.tempo_assets")
    data = os.urandom(5000)
    row = SimpleNamespace(filename="qr_acr_qg_mp38V1.dat", bytes=len(data), sha256=_sha(data))
    root = tmp_path / "engine-tables"
    downloads: list[str] = []

    def ensure(*_a, **_k):
        root.mkdir(exist_ok=True)
        if not (root / row.filename).is_file():
            downloads.append(row.filename)
            (root / row.filename).write_bytes(data)
        return root
    monkeypatch.setattr(assets, "TEMPO_TABLE_ASSETS", (row,))
    monkeypatch.setattr(assets, "tempo_table_root", lambda *a, **k: root)
    monkeypatch.setattr(assets, "ensure_tempo_tables", ensure)
    monkeypatch.setenv("WOOF_HEX_CACHE_ROOT", str(tmp_path / "hex-cache"))
    return SimpleNamespace(row=row, data=data, root=root, downloads=downloads)


def test_the_globe_uses_the_tables_a_region_brought(tempo, capsys):
    held = table_store.hex_table_path(tempo.row.filename, tempo.row.sha256)
    held.parent.mkdir(parents=True)
    held.write_bytes(tempo.data)
    assert table_store.ensure_tempo_tables() == tempo.root
    assert tempo.downloads == []
    assert (tempo.root / tempo.row.filename).samefile(held)  # one copy on the disk
    assert "used, not downloaded again" in capsys.readouterr().err


def test_a_damaged_table_is_not_taken(tempo):
    held = table_store.hex_table_path(tempo.row.filename, tempo.row.sha256)
    held.parent.mkdir(parents=True)
    held.write_bytes(b"\0" * tempo.row.bytes)
    table_store.ensure_tempo_tables()
    assert tempo.downloads == [tempo.row.filename]


def test_the_region_uses_the_tables_the_globe_brought(tempo, tmp_path):
    tempo.root.mkdir()
    (tempo.root / tempo.row.filename).write_bytes(tempo.data)
    target = tmp_path / "cache" / "rrfs-tables" / tempo.row.sha256 / tempo.row.filename
    row = {"name": tempo.row.filename, "bytes": tempo.row.bytes, "sha256": tempo.row.sha256, "target": target,
           "held": table_store.engine_table_paths(tempo.row.filename)}
    assert table_store.adopt([row]) == [tempo.row.filename]
    assert target.samefile(tempo.root / tempo.row.filename)
    source = inspect.getsource(rb._assemble_rrfs_source_unlocked)
    assert source.index("adopt(") < source.index("fetch_pinned(")


# ---------------------------------------------------------------- before the card, and by the install steps


def test_the_door_fetches_before_it_asks_the_card():
    source = inspect.getsource(forecast_door)
    assert source.index("stage_before_card(native_config") < source.index("admission = admit_native_device(")


def test_the_routes_tables_are_fetched_ahead_of_it(monkeypatch):
    calls: list[str] = []
    monkeypatch.delenv("WOOF_HEX_PHYSICS_RESOURCES_FIRST_USE", raising=False)
    monkeypatch.setattr(rb, "resolve_resource", lambda *a, **k: "here")
    monkeypatch.setattr("woof.hex.mpasphys.route_table.route_row",
                        lambda config: {"framework": {"table_source": "x:y"}} if config == "hrrrv5" else {"framework": {}})
    monkeypatch.setattr("woof.hex.mpasphys.route_table.framework_entry",
                        lambda config, name: lambda: calls.append(f"{config}/{name}"))
    rb.stage_before_card("hrrrv5")
    rb.stage_before_card("convection_permitting")
    rb.stage_before_card("hrrrv5", named_source="/a/tree")
    assert calls == ["hrrrv5/table_source"]
    monkeypatch.setenv("WOOF_HEX_PHYSICS_RESOURCES_FIRST_USE", "off")
    rb.stage_before_card("hrrrv5")
    assert len(calls) == 1


def test_the_plain_fetch_brings_the_hrrrv5_tables(monkeypatch, capsys):
    asked: list[tuple] = []
    monkeypatch.delenv(rf.FROM_ENV, raising=False)
    monkeypatch.setattr(rf, "fetch", lambda *a, pin_sets=(), **k: asked.append(tuple(pin_sets)) or {})
    monkeypatch.setattr(rb, "ensure_route_resources", lambda keys, *, pin_set=None, **k: asked.append((pin_set,)) or
                        {key: "/tree" for key in keys})
    monkeypatch.setattr(rb, "assemble_rrfs_source", lambda *a, pin_set=None, **k: asked.append((pin_set,)) or
                        {"path": "/tree"}, raising=False)
    parser = argparse.ArgumentParser()
    rb.add_physics_resources_parser(parser.add_subparsers())
    arguments = parser.parse_args(["physics-resources", "fetch"])
    assert arguments.handler(arguments) == 0
    assert json.loads(capsys.readouterr().out)["pin_sets"] == ["v8.4.2", rf.HRRRV5_PIN_SET]
    assert (rf.HRRRV5_PIN_SET,) in asked or any(rf.HRRRV5_PIN_SET in row for row in asked)


def test_doctor_names_what_the_first_globe_downloads(engine, tempo):
    (finding,) = doctor.check_gfs_v17_downloads()
    assert "aerosol files for every month" in finding.detail and "TEMPO cloud tables" in finding.detail
    assert "--cycle" in finding.remedy
    engine.folder.mkdir()
    for group in engine.manifest.values():
        for entry in group:
            (engine.folder / entry["runtime_name"]).write_bytes(b"x")
    table_store.hex_table_path(tempo.row.filename, tempo.row.sha256).parent.mkdir(parents=True)
    table_store.hex_table_path(tempo.row.filename, tempo.row.sha256).write_bytes(b"x")
    (finding,) = doctor.check_gfs_v17_downloads()
    assert finding.status == doctor.VERIFIED
