"""Towns have their plants: the satellite's blank pixels are left out of a static's cover, in new files and in kept ones."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import stat

from netCDF4 import Dataset
import numpy as np
import pytest

from woof.hex import global_door, numerics, prep_store, published_static, run_status, start_corrections


@pytest.fixture(autouse=True)
def plain(monkeypatch):
    """A plain run: no choice named, fast numerics (the suite itself runs under strict)."""
    for name in (published_static.ENV, start_corrections.ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(numerics, "is_strict", lambda: False)


def static_file(path: Path, *, mended: bool = False, green: float = 10.0) -> Path:
    with Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as data:
        data.createDimension("nCells", 4)
        data.createDimension("nMonths", 12)
        data.createVariable("greenfrac", "f4", ("nCells", "nMonths"))[:] = green * np.arange(1, 13)[None, :] / 12
        data.createVariable("shdmin", "f4", ("nCells",))[:] = green / 12
        data.createVariable("shdmax", "f4", ("nCells",))[:] = green
        data.createVariable("landmask", "i4", ("nCells",))[:] = 1
        if mended:
            data.setncattr(*published_static.BLANKS)
    return path


def read(path: Path, *names: str):
    with Dataset(path) as data:
        return [np.asarray(data[name][:]).reshape(4, -1) for name in names]


def test_a_published_file_and_a_start_from_it_take_the_packages_plant_cover(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS: two thirds of the pixels of a town are blank in the satellite's data and count as bare
    ground in the four published files, so London starts a July day at 23 % green for 43 %."""
    plants = tmp_path / "plants"
    plants.mkdir()
    months = np.arange(12, dtype=np.float32) + 40
    np.savez(plants / "x1.4.npz", cell=np.array([1], np.int32), factor=np.array([3], np.float32),
             whole=np.array([2], np.int32), months=months[None])
    monkeypatch.setattr(published_static.write_plant_cover, "__defaults__", (plants,))
    file = static_file(tmp_path / "x1.4.native.static.nc")
    row = {"static_sha256": hashlib.sha256(file.read_bytes()).hexdigest(), "static_bytes": file.stat().st_size,
           "sea_to_land": 0, "cells": []}
    monkeypatch.setattr(published_static, "table", lambda *a: {"x1.4": row})
    before = file.read_bytes()
    start = static_file(tmp_path / "init.nc")
    with published_static.as_read(file, tmp_path, lambda text: None) as (copy, record):
        seen = read(copy, "greenfrac", "shdmin", "shdmax")
    published_static.complete_start(start, record)
    assert record["plant_cover_cells"] == 2 and file.read_bytes() == before
    old, = read(file, "greenfrac")
    for green, least, most in (seen, read(start, "greenfrac", "shdmin", "shdmax")):
        assert np.array_equal(green[[0, 3]], old[[0, 3]]) and np.array_equal(green[2], months)
        assert np.allclose(green[1], 3 * old[1])
        assert np.array_equal(least[:, 0], green.min(axis=1)) and np.array_equal(most[:, 0], green.max(axis=1))
    monkeypatch.setenv(published_static.ENV, "stored")
    with published_static.as_read(file, tmp_path) as (same, _):
        assert same == file


#: mesh: cells that keep a factor, cells that keep twelve months, and the checksum of the packed values
#: (tools/make_published_plant_cover.py).
PACKED: dict[str, tuple[int, int, str]] = {
    "x1.10242": (1080, 642, "cda56049e6d471c9b466fc34927ca6953fbd1e88e5761d3aa501c97e6509549d"),
    "x1.40962": (3573, 1495, "d1366ff9689e3cf5433d91ba210b04d378bc027b68165229beb0b1a5c76e3dcc"),
    "x1.163842": (9577, 3389, "cfd86198adf6cedc4a75ed77ee65e0c45444bdfd52be8bc882e78f2698f21852"),
    "x1.655362": (21039, 7922, "fd332094e1d84000cfa656507d2d8c3f654869c95fdea95a9aafdaf3aefde429"),
}


@pytest.mark.parametrize("mesh", published_static.table())
def test_the_package_holds_the_plant_cover_of_every_published_file(mesh):
    with np.load(published_static.PLANTS / f"{mesh}.npz", allow_pickle=False) as kept:
        values = {name: kept[name] for name in ("cell", "factor", "whole", "months")}
    digest = hashlib.sha256(b"".join(values[name].tobytes() for name in sorted(values))).hexdigest()
    assert (values["cell"].size, values["whole"].size, digest) == PACKED[mesh]
    assert values["factor"].min() > 0.99 and values["months"].max() <= 100 and not set(values["cell"]) & set(values["whole"])


def made_here(folder: Path, file: Path, builder: str = "last month's") -> Path:
    receipt = folder / "static-receipt.json"
    receipt.with_name("global-static.json").write_text(json.dumps(
        {"flags": ["--native-init", "--native-gwd-static"], "grid_sha256": "g", "builder_sha256": builder,
         "static_sha256": hashlib.sha256(file.read_bytes()).hexdigest()}), encoding="utf-8")
    return receipt


@pytest.mark.parametrize("mended,published,same_builder,plain_run,exact_run", [
    (False, False, False, False, True), (True, False, False, True, False), (False, True, False, True, True),
    (False, False, True, True, True)])
def test_the_cache_serves_each_mode_its_own_plant_cover(tmp_path, monkeypatch, mended, published, same_builder, plain_run,
                                                        exact_run):
    """The last row: a builder from before the repair wrote the file, and would write it again on every run."""
    builder = tmp_path / "rw_mpas_static"
    builder.write_bytes(b"builder")
    monkeypatch.setattr("woof.hex.engines.resolve", lambda *a, **k: builder)
    file = static_file(tmp_path / "x1.4.native.static.nc", mended=mended)
    receipt = made_here(tmp_path, file, *([hashlib.sha256(b"builder").hexdigest()] if same_builder else []))
    if published:
        monkeypatch.setattr(published_static, "table", lambda *a: {
            "x1.4": {"static_sha256": hashlib.sha256(file.read_bytes()).hexdigest()}})
    argv = ["--receipt", str(receipt), "--native-init", "--native-gwd-static"]
    assert global_door._static_receipt_matches(file, receipt, "g", argv)
    assert global_door._static_receipt_matches(file, receipt, "g", [*argv, "--native-subpixels"])
    assert global_door._static_suits(file, receipt, False) is plain_run
    assert global_door._static_suits(file, receipt, True) is exact_run


@pytest.mark.parametrize("builds", [True, False])
def test_an_older_builders_file_in_the_cache_is_made_again_or_kept(tmp_path, monkeypatch, capsys, builds):
    """THE BREAKAGE THIS PREVENTS: the 15 and 10 km globes have no ready file; the one a machine built last month would serve
    bare towns for good, and one that cannot be built again must not be lost."""
    file = static_file(tmp_path / "x1.4.native.static.nc")
    before, receipt = file.read_bytes(), made_here(tmp_path, file)
    fresh = static_file(tmp_path / "fresh.nc", mended=True, green=30.0)
    engine = tmp_path / "rw_mpas_static"
    engine.write_text("#!/bin/sh\nif [ \"$1\" = --help ]; then echo '--native-init --native-gwd-static'; exit 0; fi\n"
                      + (f"cp {fresh} {file}\n" if builds else "echo 'no geography root' >&2; exit 1\n"), encoding="utf-8")
    engine.chmod(engine.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr("woof.hex.engines.resolve", lambda *a, **k: engine)
    monkeypatch.setattr(global_door, "_register", lambda *a: None)
    argv = ["--grid", "g.nc", "--out", str(file), "--native-init", "--native-gwd-static", "--receipt", str(receipt)]
    value = {"mesh": {"id": "x1.4", "grid_sha256": "g"}, "static_argv": argv, "commands": {},
             "paths": {"grid": "g.nc", "static": str(file), "mesh_rows": str(tmp_path / "rows.json")}}
    status = run_status.StatusWriter(tmp_path / "run", "global", stages=("static",))
    global_door.stage_static(value, status)
    assert file.read_bytes() == (fresh.read_bytes() if builds else before) and not list(tmp_path.glob("*.held"))
    assert ("is kept from an earlier run" in capsys.readouterr().out) is not builds


def test_a_plain_run_takes_the_plain_ready_file_and_exact_mode_mpas_as_own(tmp_path, monkeypatch):
    asked = []

    def fetch(kind, *, url, output, **pin):
        asked.append(url)
        Path(output).write_bytes(b"x")

    monkeypatch.setattr("woof.table_assets._rw_asset", fetch)
    ready = lambda url: {"url": url, "bytes": 1, "sha256": hashlib.sha256(b"x").hexdigest()}  # noqa: E731
    value = {"mesh": {"id": "x1.4", "grid_sha256": "g", "static": ready("original"), "static_plain": ready("plain")}}
    status = run_status.StatusWriter(tmp_path / "run", "global", stages=("static",))
    for words in ([], ["--native-subpixels"]):
        global_door._fetch_ready_static({**value, "static_argv": ["--native-init", *words]}, tmp_path / "s.nc",
                                        tmp_path / "static-receipt.json", status)
    assert asked == ["plain", "original"]


def test_a_stored_static_with_bare_towns_is_not_served(tmp_path, monkeypatch):
    grid = tmp_path / "g.nc"
    grid.write_bytes(b"grid")
    argv = ["rw_mpas_static", "--grid", str(grid), "--out", str(tmp_path / "s.nc"), "--geog", str(tmp_path / "none")]
    monkeypatch.setattr(prep_store, "engine_identity", lambda *a: {"class": "b"})
    options = lambda *words: prep_store.static_request([*argv, *words], {}, "pin")[1]["options"]  # noqa: E731
    assert options()["blank_plants"] == "left out"
    assert "blank_plants" not in options("--native-subpixels") and "blank_plants" not in options("--terrain-only")


def test_the_forks_static_is_its_own_in_exact_mode_only(tmp_path, monkeypatch):
    from woof.hex.mpasphys.rrfs import cold_start_rrfs as cold
    row = cold.producer_for_suite("hrrrv5")[1]
    monkeypatch.setattr(cold, "stage_missing_static_geog", lambda *a: None)
    monkeypatch.setattr(cold, "refuse_missing_static_geog", lambda *a: None)
    monkeypatch.setattr(prep_store, "engine_identity", lambda *a: {"class": "b"})
    monkeypatch.setattr(cold, "_dataset_fingerprint", lambda where: {})
    grid = tmp_path / "g.nc"
    grid.write_bytes(b"grid")

    def request():
        job = cold.static_job(row, grid=grid, geog=tmp_path, out=tmp_path / "s.nc", valid_time="2026-12-23_00:00:00")
        return job["config"].get("native_subpixels", False), cold.fork_static_request(job, grid, "hrrrv5", row, {})[1]

    native, material = request()
    assert native is False and material["blank_plants"] == "left out"
    monkeypatch.setenv(start_corrections.ENV, "none")  # what every door sets for exact mode
    native, material = request()
    assert native is True and "blank_plants" not in material and material["config"]["native_subpixels"] is True


@pytest.mark.parametrize("says, told", [({"corrections": ["ground_air"]}, True), ({"lbc_series": True}, False)])
def test_an_older_producer_is_not_told_of_the_form_it_only_has(tmp_path, says, told):
    """gpuwm 3.0.20's refuses the word, and an exact hrrrv5 start beside it stopped in its static."""
    from woof.hex.mpasphys.rrfs import cold_start_rrfs as cold
    worker = tmp_path / "worker"
    worker.write_text(f"#!/bin/sh\nif [ \"$1\" = --capabilities ]; then echo '{json.dumps(says)}'; else cat; fi\n")
    worker.chmod(0o755)
    job = {"stage": "static", "config": {"native_subpixels": True, "tile_workers": 1}}
    ran = cold.run_jobs(worker, [job], tmp_path / "logs")[0]["result"]["config"]
    assert ran == ({"native_subpixels": True, "tile_workers": 1} if told else {"tile_workers": 1})
