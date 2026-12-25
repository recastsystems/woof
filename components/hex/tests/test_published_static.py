"""The published 240 to 30 km statics are read without the false water beside 180 degrees (woof.hex.published_static)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from netCDF4 import Dataset
import numpy as np
import pytest

from woof.hex import numerics, published_static

DATA = published_static.TABLE.parent
#: mesh: cells, those that were sea, and the checksum of the row's cells as the table was made from the three builds
#: (tools/make_published_static_repairs.py).
ROWS = {
    "x1.10242": (1, 0, "73d4fbcd010eefb17d552db279774a045cb9d8df7b55be595b31d51b86b007ca"),
    "x1.40962": (1, 0, "4fd3544435f778680be1ff7e8a2385a362fe6b9fdcfcfb1e6d01141f624ed789"),
    "x1.163842": (9, 1, "b0ff7e19702d7241714b435c58a42657a21424d268d56bdc7730d12e8c1ac9b5"),
    "x1.655362": (37, 19, "2932cc27ea46b7a0abd595a8b33fca27d79cb43f844285f48c0e5d128f00082c"),
}
LAND = {"landmask", "ivgtyp", "isltyp", "snoalb", "soiltemp", "greenfrac", "shdmin", "shdmax", "albedo12m"}


@pytest.mark.parametrize("mesh", ROWS)
def test_the_table_is_the_one_made_for_the_published_file(mesh):
    """THE BREAKAGE THIS PREVENTS: a value edited by hand, or a new published file (global-runs.v1.json) whose cells the
    table no longer finds: the 30 km globe has 19 land cells as sea again, and nothing says so."""
    cells, sea, digest = ROWS[mesh]
    row = published_static.table()[mesh]
    ready = json.loads((DATA / "global-runs.v1.json").read_text(encoding="utf-8"))["meshes"][mesh]["static"]
    assert (row["static_sha256"], row["static_bytes"]) == (ready["sha256"], ready["bytes"])
    assert (len(row["cells"]), row["sea_to_land"]) == (cells, sea)
    assert hashlib.sha256(json.dumps(row["cells"], sort_keys=True).encode()).hexdigest() == digest
    for item in row["cells"]:
        assert abs(abs(item["lon"]) - 180) < 0.7
        if "landmask" in item["fields"]:
            assert LAND <= set(item["fields"]) and item["fields"]["landmask"] == 1
            assert item["fields"]["ivgtyp"] != 17 and item["fields"]["isltyp"] != 14


def test_every_published_static_has_a_row():
    meshes = json.loads((DATA / "global-runs.v1.json").read_text(encoding="utf-8"))["meshes"]
    assert {mesh for mesh, row in meshes.items() if (row.get("static") or {}).get("url")} == set(published_static.table())


@pytest.fixture
def plain(monkeypatch):
    """A plain run: no choice named, fast numerics (the suite itself runs under strict)."""
    monkeypatch.delenv(published_static.ENV, raising=False)
    monkeypatch.setattr(numerics, "is_strict", lambda: False)


@pytest.fixture
def small(tmp_path, plain, monkeypatch):
    """A four-cell static and a table that names it."""
    path = tmp_path / "x1.4.native.static.nc"
    with Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as data:
        data.createDimension("nCells", 4)
        data.createDimension("nMonths", 12)
        data.createVariable("landmask", "i4", ("nCells",))[:] = [0, 1, 1, 0]
        data.createVariable("greenfrac", "f4", ("nCells", "nMonths"))[:] = 0
    row = {"static_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "static_bytes": path.stat().st_size,
           "sea_to_land": 1, "cells": [{"cell": 3, "lat": 0, "lon": 180,
                                        "fields": {"landmask": 1, "greenfrac": [float(m) for m in range(12)]}}]}
    monkeypatch.setattr(published_static, "table", lambda *a: {"x1.4": row})
    return path


def fields(path):
    with Dataset(path) as data:
        return np.asarray(data["landmask"][:]).tolist(), np.asarray(data["greenfrac"][:])


def test_the_published_file_is_read_repaired_and_stays_as_it_was(small, tmp_path):
    before, said = small.read_bytes(), []
    with published_static.as_read(small, tmp_path, said.append) as (path, record):
        land, green = fields(path)
        assert land == [0, 1, 1, 1] and green[3].tolist() == list(range(12)) and not green[:3].any()
        assert (record["form"], record["chosen_by"], record["cells"], record["sea_to_land"]) == ("repaired", "default", 1, 1)
        assert path != small
    assert not path.exists() and small.read_bytes() == before
    assert len(said) == 1 and "1 cell beside 180 degrees" in said[0] and published_static.ENV in said[0]


def test_the_start_takes_the_cells_its_vertical_artifact_still_has_as_sea(small, tmp_path):
    """THE BREAKAGE THIS PREVENTS: land use of tundra beside a land mask that says sea (published_static.complete_start)."""
    start = tmp_path / "init.nc"
    with Dataset(start, "w", format="NETCDF3_64BIT_OFFSET") as data:
        data.createDimension("Time", None)
        data.createDimension("nCells", 4)
        data.createDimension("nMonths", 12)
        data.createVariable("landmask", "i4", ("nCells",))[:] = 0
        data.createVariable("greenfrac", "f4", ("Time", "nCells", "nMonths"))[0] = np.zeros((4, 12))
    published_static.complete_start(start, None)
    published_static.complete_start(start, {"form": "stored", "mesh": "x1.4"})
    assert fields(start)[0] == [0, 0, 0, 0]
    published_static.complete_start(start, {"form": "repaired", "mesh": "x1.4"})
    land, green = fields(start)
    assert land == [0, 0, 0, 1] and green[0, 3].tolist() == list(range(12)) and not green[0, :3].any()


@pytest.mark.parametrize("why", ["another file", "stored", "strict"])
def test_every_other_reading_is_the_file_itself(small, tmp_path, monkeypatch, why):
    if why == "another file":  # the same size, another content
        raw = bytearray(small.read_bytes())
        raw[-1] ^= 1
        small.write_bytes(raw)
    elif why == "stored":
        monkeypatch.setenv(published_static.ENV, "stored")
    else:
        monkeypatch.setattr(numerics, "is_strict", lambda: True)
    said = []
    with published_static.as_read(small, tmp_path, said.append) as (path, record):
        assert path == small
        assert record is None if why == "another file" else record["form"] == "stored"
    assert not said and small.is_file()


def test_a_word_it_does_not_know_is_refused(monkeypatch):
    monkeypatch.setenv(published_static.ENV, "on")
    with pytest.raises(ValueError, match="repaired, stored"):
        published_static.choice()


def test_exact_mode_reads_the_file_as_stored_and_makes_a_repaired_start_again(tmp_path, plain, monkeypatch):
    """THE BREAKAGE THIS PREVENTS: an exact global run beside a plain one in the same folder takes the plain run's start
    and is no longer MPAS-A's in the cells the table has."""
    from woof.hex import global_door
    assert published_static.environment("exact") == {published_static.ENV: "stored"}
    assert published_static.environment("correct") == published_static.environment(None) == {}
    init = tmp_path / "init.nc"
    init.write_bytes(b"x")
    (tmp_path / "init-source-receipt.json").write_text(json.dumps(
        {"cycle": "2026-12-20T00", "source": "gfs", "init": {"path": str(init)}}), encoding="utf-8")
    value = {"paths": {"init": str(init)}, "source": "gfs", "cycle": "2026-12-20T00", "physics": {"mode": "correct"}}
    exact = {**value, "physics": {"mode": "exact"}}
    assert global_door._init_matches(value) and global_door._init_matches(exact)  # an older version's start is kept
    Path(f"{init}.provenance.json").write_text(json.dumps({"published_static": {"form": "repaired"}}), encoding="utf-8")
    assert global_door._init_matches(value) and not global_door._init_matches(exact)
    monkeypatch.setenv(published_static.ENV, "repaired")  # a named choice holds in exact mode too
    assert published_static.environment("exact") == {} and global_door._init_matches(exact)


def test_a_mirror_without_the_file_is_asked_once_and_the_static_is_built(tmp_path, monkeypatch, capfd):
    """The state on the day of a release, before the four files are uploaded: one request, the reason on the screen, the
    build. THE BREAKAGE THIS PREVENTS: the screen read "static: done in 0 s" and named no reason before the build, or
    before it stopped for want of a geography the user had not been told of."""
    from woof import table_assets
    from woof.geog_assets import GeogFetchError
    from woof.hex import engines, global_door
    from woof.hex.run_status import StatusWriter
    mesh = tmp_path / "meshes"
    mesh.mkdir()
    grid, static, asked = mesh / "x1.10242.grid.nc", mesh / "x1.10242.native.static.nc", []

    def missing(kind, **options):
        asked.append(options["url"])
        raise GeogFetchError("rw_fetch asset: HTTP error: http status: 404")
    monkeypatch.setattr(table_assets, "_rw_asset", missing)
    builder = tmp_path / "rw_mpas_static"
    builder.write_text("#!/bin/sh\n[ \"$1\" = --help ] && echo --native-init --native-gwd-static && exit 0\n"
                       "echo no geography root >&2; exit 2\n", encoding="utf-8")
    builder.chmod(0o755)
    monkeypatch.setattr(engines, "resolve", lambda *a, **k: builder)
    row = json.loads((DATA / "global-runs.v1.json").read_text(encoding="utf-8"))["meshes"]["x1.10242"]
    value = {"mesh": {**row, "id": "x1.10242"}, "commands": {},
             "paths": {"grid": str(grid), "static": str(static), "mesh_rows": str(mesh / "rows.json")},
             "static_argv": ["--grid", str(grid), "--out", str(static), "--receipt", str(mesh / "r.json"),
                             "--native-init", "--native-gwd-static"]}
    status = StatusWriter(tmp_path / "work", "global", stages=("static",))
    with pytest.raises(global_door.GlobalDoorError, match="no geography root"):
        global_door.stage_static(value, status)
    said = capfd.readouterr().out
    assert asked == [row["static"]["url"]]
    assert said.count("no ready static file of x1.10242") == 1 and "404" in said and "woof fetch-geog" in said
    events = [json.loads(line)["event"] for line in status.events_path.read_text(encoding="utf-8").splitlines()]
    assert events.count("stage-start") == 1 and not list(mesh.glob("*.fetch"))


def test_the_surface_series_reads_it_repaired(small, tmp_path, monkeypatch):
    from woof.hex import surface_series
    seen = []

    def run(command, **_):
        seen.append(fields(command[command.index("--static") + 1])[0])
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(surface_series, "resolve", lambda *a: Path("rw_sfc_series"))
    monkeypatch.setattr(surface_series, "load_table", lambda *a: {})
    monkeypatch.setattr(surface_series, "resolve_source", lambda *a: {"id": "gfs"})
    monkeypatch.setattr(surface_series.subprocess, "run", run)
    args = SimpleNamespace(table=None, source="gfs", engine=None, cycle="2026-12-20T00", hours=6, static=small,
                           out=tmp_path / "sfc.nc", receipt=None, jobs=None, threads=None, interval_hours=None,
                           staged=None, forecast_cycle=None)
    assert surface_series.run_surface_series(args) == 0 and seen == [[0, 1, 1, 1]]


@pytest.mark.parametrize("record,land", [({"published_static": {"form": "repaired"}}, [0, 1, 1, 1]),
                                         ({"published_static": {"form": "stored"}}, [0, 1, 1, 0]), ({}, [0, 1, 1, 0])],
                         ids=["repaired", "stored", "an older version's"])
def test_a_start_made_again_for_another_land_model_keeps_its_form(small, tmp_path, monkeypatch, record, land):
    """THE BREAKAGE THIS PREVENTS (init_physics, soil replay): a Noah start of a repaired globe could not be made again for
    RUC, because its record named the private copy, removed by then; with the published file alone the false water came
    back. The vertical artifact, here the engine's stand-in, still has the cell as sea."""
    from test_ruc_replay_start_time import _replayed
    read = []

    def engine(static, out):
        read.append((static, fields(static)[0]))
        with Dataset(out, "r+") as data:
            data.createVariable("landmask", "i4", ("nCells",))[:] = [0, 1, 1, 0]
    out, receipt = _replayed(tmp_path, monkeypatch, static=small, record=record, seen=engine)
    with Dataset(out) as data:
        assert data["landmask"][:].tolist() == land
    (static, given), = read
    assert given == land and (static == small) is (land[3] == 0)
    assert receipt["replay_argv"][receipt["replay_argv"].index("--static") + 1] == str(small)
    assert receipt["published_static"]["form"] == ("repaired" if land[3] else "stored")


def test_the_command_that_is_kept_names_the_published_file():
    kept = ["rw_mpas_init", "--met", "MET", "--static", "x1.4.native.static.nc", "--out", "init.nc"]
    assert published_static.reading(kept, Path("copy")) == [*kept[:4], "copy", *kept[5:]]
    assert kept[4] == "x1.4.native.static.nc"
