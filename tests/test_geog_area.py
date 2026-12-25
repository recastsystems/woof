"""A run fetches the geography tiles under its own domains, not the whole world.

What this closes: the README's first forecast, three hours over one part of Missouri, was refused until
``woof fetch-geog`` had downloaded 2.6 GB and unpacked 28 GB, seven soil datasets among them of which a
regional forecast reads two (3.0.19).
"""
from __future__ import annotations

import http.server
import importlib.util
import io
import json
from multiprocessing.pool import ThreadPool
from pathlib import Path
import tarfile
import threading

import numpy as np
import pytest

from woof import geog_area, geog_assets
from woof.geog_assets import GeogFetchError
from test_go_dry_run_geography import REAL_GEOGRAPHY_REFUSAL   # read before tests/conftest.py's pin replaces it

INDEX = ("type=categorical\nprojection=regular_ll\ndx=1.0\ndy=1.0\nknown_x=1.0\nknown_y=1.0\nknown_lat=-89.5\n"
         "known_lon=-179.5\nwordsize=2\ntile_x=60\ntile_y=60\ntile_z=60\niswater=17\n")


def _indexer():
    path = Path(__file__).resolve().parents[1] / "tools" / "build_geog_tile_index.py"
    spec = importlib.util.spec_from_file_location("build_geog_tile_index", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A small published archive of the globe with its table, served with byte ranges."""
    rng = np.random.default_rng(3)
    files = {"land/index": INDEX.encode()}
    for y in range(1, 181, 60):
        for x in range(1, 361, 60):
            files[f"land/{x:05d}-{x + 59:05d}.{y:05d}-{y + 59:05d}"] = rng.integers(0, 9999, 60**3).astype(">i2").tobytes()
    published = tmp_path / "published"
    published.mkdir()
    with tarfile.open(published / "land.tar.bz2", "w:bz2") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    _indexer().index(str(published / "land.tar.bz2"), str(tmp_path), ThreadPool(2))
    monkeypatch.setattr(geog_area, "TABLES", tmp_path)
    geog_area.table.cache_clear()
    archive = (published / "land.tar.bz2").read_bytes()
    sent = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            first, last = (int(v) for v in self.headers["Range"].removeprefix("bytes=").split("-"))
            body = archive[first:last + 1]
            sent.append(len(body))
            self.send_response(206)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/land.tar.bz2", files, archive, sent
    server.shutdown()
    geog_area.table.cache_clear()


def test_single_tiles_come_out_of_the_published_archive(world, tmp_path):
    url, files, archive, sent = world
    tiles = geog_area.table("land.tar.bz2")
    wanted = ["land/00121-00180.00061-00120", "land/00301-00360.00121-00180"]
    geog_area.fetch_members(tiles, wanted, tmp_path / "out", [url])
    assert {path.name for path in (tmp_path / "out" / "land").iterdir()} == {name[5:] for name in wanted}
    for name in wanted:
        assert (tmp_path / "out" / name).read_bytes() == files[name]
    assert sum(sent) < len(archive) / 2 and abs(sum(sent) - geog_area.download_bytes(tiles, wanted)) < 64
    # every member, so every block boundary is crossed once
    geog_area.fetch_members(tiles, list(files), tmp_path / "all", [url])
    assert all((tmp_path / "all" / name).read_bytes() == data for name, data in files.items())


def test_a_connection_that_closes_part_way_is_asked_again(world, tmp_path, monkeypatch):
    """http.client.IncompleteRead is no OSError: a first run on a poor line ended in its traceback."""
    from http.client import IncompleteRead
    from urllib.request import urlopen
    url, files, _, _ = world
    monkeypatch.setattr(geog_area.time, "sleep", lambda seconds: None)
    closed = []

    def opener(request, timeout):
        response = urlopen(request, timeout=timeout)
        if not closed:
            closed.append(request)

            def read():
                raise IncompleteRead(b"half", 4)
            response.read = read
        return response
    name = "land/00121-00180.00061-00120"
    geog_area.fetch_members(geog_area.table("land.tar.bz2"), [name], tmp_path / "out", [url], opener=opener)
    assert closed and (tmp_path / "out" / name).read_bytes() == files[name]


def test_changed_bytes_never_land(world, tmp_path):
    url, files, _, _ = world
    tiles = geog_area.table("land.tar.bz2")
    name = "land/00121-00180.00061-00120"
    offset, size, _ = tiles.members[name]
    tiles.members[name] = (offset, size, b"\0" * 32)
    with pytest.raises(GeogFetchError, match="SHA-256"):
        geog_area.fetch_members(tiles, [name], tmp_path / "out", [url])
    assert not (tmp_path / "out" / name).exists()


def test_the_tiles_under_a_domain(world):
    tiles = geog_area.table("land.tar.bz2")

    def under(*box):
        south, north, west, east = box
        lat, lon = np.meshgrid(np.linspace(south, north, 9), np.linspace(west, east, 9))
        return {name[5:] for name in geog_area.tiles_under("land", tiles, [(lat, (lon + 180) % 360 - 180)])}
    assert under(-10, 10, -30, -28) == {"00121-00180.00061-00120"}
    # 16 source cells beyond an edge bring the next tile
    assert under(-10, 10, -30, -10) == {"00121-00180.00061-00120", "00181-00240.00061-00120"}
    # across 180 degrees: both edge columns, with the rows above and below that the coast repair reads
    assert under(-10, 10, 175, 185) == {f"{x}.{y}" for x in ("00001-00060", "00301-00360")
                                        for y in ("00001-00060", "00061-00120", "00121-00180")}


def test_a_few_tiles_are_read_as_part_of_the_whole_dataset(world, tmp_path):
    from woof.static.geog import GeogDataset
    url, files, _, _ = world
    tiles = geog_area.table("land.tar.bz2")
    whole, part = tmp_path / "whole", tmp_path / "part"
    geog_area.fetch_members(tiles, list(files), whole, [url])
    geog_area.fetch_members(tiles, ["land/00001-00060.00001-00060"], part, [url])
    (part / "land" / "index").write_text(geog_area._whole_index("land", tiles))
    one, other = GeogDataset(whole / "land"), GeogDataset(part / "land")
    assert (one.nx_global, one.ny_global, one.wraps_x) == (360, 180, True)
    assert (other.nx_global, other.ny_global, other.wraps_x) == (360, 180, True)
    with pytest.raises(FileNotFoundError, match="is absent"):
        other.read_window(100, 110, 5, 9)
    assert np.array_equal(one.read_window(-3, 0, 5, 9).raw, one.read_window(357, 360, 5, 9).raw)
    assert np.array_equal(one.read_window(2, 40, 5, 9).raw, other.read_window(2, 40, 5, 9).raw)


@pytest.fixture
def missouri(tmp_path, monkeypatch, _posted_gfs_cycle):
    """The README's quickstart configuration on a computer without geography."""
    from woof.cli import main
    monkeypatch.setenv("GPUWM_CASE_DATA_ROOT", str(tmp_path / "case-data"))
    config = tmp_path / "forecast.toml"
    assert main(["domain", "--point=37.5,-90", "--point-extent-km", "720", "--root-dx", "12", "--card", "32gb",
                 "--source", "gfs", "--cycle", "2024-05-21T00", "--hours", "3", "--out", str(config)]) == 0
    return config


def test_the_quickstart_reads_a_few_tiles_of_two_soil_folders(missouri):
    needs = {need.archive.dataset: need for need in geog_area.needs(missouri)}
    soil = {name.split("/")[1] for name in needs["soilgrids"].names}
    assert soil == {"texture_top", "texture_bot"}
    assert all(need.tiles is not None or (geog_area.PACKAGED / name / "index").is_file()
               for name, need in needs.items())
    size = sum(geog_area.download_bytes(need.tiles, [n for n in need.names if not n.endswith("/index")])
               for need in needs.values() if need.tiles is not None)
    assert 1e6 < size < 80e6


def test_a_run_gets_its_tiles_beside_the_root_and_a_whole_tree_stays_as_it_is(missouri, tmp_path, monkeypatch):
    root = geog_assets.default_geog_root()
    asked = []

    def fetch(need, absent, work, tree, progress, opener):
        asked.append(need.archive.dataset)
        for name in absent if need.tiles is not None else [f"{need.archive.dataset}/index"]:
            (work / name).parent.mkdir(parents=True, exist_ok=True)
            size = 0 if name.endswith("/index") else need.tiles.members[name][1]
            (work / name).write_bytes(b"\0" * size)
    monkeypatch.setattr(geog_area, "_fetch_need", fetch)
    monkeypatch.setattr(geog_assets, "repair_gmted_east_of_180", lambda *a, **k: 0)
    monkeypatch.setattr(geog_assets, "validate_dataset_dir", lambda tree, name: ((tree / name / "index").is_file(), ""))
    tree = geog_area.stage_for_run(root, missouri, progress=lambda line: None)
    assert tree == root / "regional" and asked
    # a reader that asks only for an index must not take four tiles for the world
    assert [path.name for path in root.iterdir()] == ["regional"]
    asked.clear()
    assert geog_area.stage_for_run(root, missouri, progress=lambda line: None) == tree and not asked
    whole = tmp_path / "whole"
    for name in geog_assets.geography_for_run(missouri)["paths"]:
        (whole / name).mkdir(parents=True)
        (whole / name / "index").write_text("")
    assert geog_area.stage_for_run(whole, missouri) == whole and not asked
    with pytest.raises(GeogFetchError, match="does not exist"):
        geog_area.stage_for_run(tmp_path / "mistyped", missouri)


def test_go_check_and_fetch_geog_say_the_size_and_need_nothing_staged(missouri, monkeypatch, capsys):
    from woof import go_cli
    from woof.cli import main
    monkeypatch.setattr(go_cli, "geography_refusal", REAL_GEOGRAPHY_REFUSAL)
    capsys.readouterr()
    assert main(["go", str(missouri), "--dry-run"]) == 0
    assert "fetches this run's own tiles first" in capsys.readouterr().out
    from argparse import Namespace

    from woof.cli import _check_geography
    assert _check_geography(Namespace(config=str(missouri), prepared_root=None)) is None
    assert "fetches this run's own tiles first" in capsys.readouterr().err
    assert main(["fetch-geog", "--config", str(missouri), "--tiles", "--list"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["reads_from"].endswith("regional") and "tiles first" in plan["summary"]
    # woof prep and downscale read the root itself, and their refusals name this command: it stages whole datasets
    asked = []
    monkeypatch.setattr(geog_assets, "fetch_geog", lambda **k: asked.append(k))
    assert main(["fetch-geog", "--config", str(missouri)]) == 0
    assert asked[0]["root"] == geog_assets.default_geog_root() and "topo_gmted2010_30s" in asked[0]["datasets"]


def test_a_static_source_already_staged_is_not_fetched_again(tmp_path):
    held = tmp_path / "static_sources" / "hrrr-conus-v4" / "soil.nc"
    held.parent.mkdir(parents=True)
    held.write_bytes(b"soil")
    geog_area._share_static_sources(tmp_path, tmp_path / "regional")
    assert (tmp_path / "regional" / "static_sources" / "hrrr-conus-v4" / "soil.nc").read_bytes() == b"soil"
