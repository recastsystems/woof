"""A kept hex run's store holds its cells' own values, and its data tiles are drawn cell for cell by default, with the
mesh's cell centres, each hour listed only once it is whole (woof.hex.store_record, woof.hex.store_tiles,
woof.hex.mesh_centres).

THE BREAKAGE THESE PIN (a 2.25 km run, 24 Nov 2026): the store was kept with the interpolating remap, its tiles were
read bilinearly from 1.86 km grids, every 2.25 km cell showed about five values, and the manifest lacked
run.meshCells, so the globe could not show the cells it outlined; the cell centres and run.cells were then put beside
the tiles by hand; two workers were drawing one hour at once and both lost it; and hours were listed before all their
planes had arrived. The unit tests need no engine; the real-run proofs (that run's mesh, a 60 km global run and a
3 km regional run taken from their forecast folders to a globe by the one command, finished and hour by hour) were
made on full runs, outside this suite."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from woof.hex import mesh_centres, store_record
from woof.hex.store_record import StoreError


def _exe(path: Path, text: str = "#!/bin/sh\nexit 0\n") -> Path:
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_a_new_store_keeps_each_cells_own_value(tmp_path, monkeypatch):
    convert, renderer = _exe(tmp_path / "rw_mpas_convert"), _exe(tmp_path / "rw_wrfbatch")
    views = [{"name": "tier-2p3km", "role": "tier", "window": "latlon:36.0000,40.0000,-124.0000,-118.0000,0.0200",
              "inside": [-124.0, -118.0, 36.0, 40.0], "nx": 301, "ny": 201, "spacing_km": 2.2, "points": 60501}]
    # The 'all' keep profile passes no flag to the importer (the globe profile asks the importer first).
    # The frame route: the per-view converter call (views-all asks for the same remap: test_store_record).
    record = store_record.Record(tmp_path / "case", mesh=tmp_path / "absent.grid.nc", init=None,
                                 start="2026-11-23_18:00:00", case="case", convert_exe=convert,
                                 renderer_exe=renderer, views=views, cpu_threads=2, keep_profile="all",
                                 keep_route="frame")
    index = json.loads((record.root / "index.json").read_text())
    assert record.remap == "cells" and index["converter"]["remap"] == "cells"
    # The converter is asked for the cells remap.
    seen = []

    class Done:
        returncode, stdout, stderr = 2, "", "stop here"

    monkeypatch.setattr(store_record.subprocess, "run", lambda command, **kw: seen.append(command) or Done())
    # Where wait4 exists the converter runs through _run_measured (red on the base on Linux: seen stayed empty).
    monkeypatch.setattr(store_record, "_run_measured", lambda command, env: (seen.append(command) or Done(), {}))
    history = tmp_path / "diag.2026-11-23_19.00.00.nc"
    history.write_bytes(b"CDF")
    row = record._keep_view_hour(views[0], history, 1, 2)
    assert not row["ok"]
    command = seen[0]
    assert command[command.index("--remap") + 1] == "cells", command


def test_a_store_kept_before_keeps_its_own_remap(tmp_path):
    convert, renderer = _exe(tmp_path / "rw_mpas_convert"), _exe(tmp_path / "rw_wrfbatch")
    root = tmp_path / "case" / "store"
    root.mkdir(parents=True)
    views = [{"name": "global", "role": "globe", "inside": [-180, 180, -90, 90], "spacing_km": 44.0}]
    (root / "index.json").write_text(json.dumps({
        "schema": store_record.SCHEMA, "plan": {"views": views}, "views": {}, "not_kept": [],
        "converter": {"remap": "product"}, "renderer": {"sha256": store_record.render_door.sha256_file(renderer)}}))
    record = store_record.Record(tmp_path / "case", mesh=tmp_path / "absent.grid.nc", init=None,
                                 start="2026-11-23_18:00:00", case="case", convert_exe=convert,
                                 renderer_exe=renderer, cpu_threads=2)
    assert record.remap == "product"


def test_the_interpolating_remap_is_the_named_option():
    import argparse

    commands = argparse.ArgumentParser().add_subparsers(dest="command")
    store_record.add_store_parsers(commands)
    assert commands.choices["store"].parse_args(["RUN"]).remap is None  # the store's own default: cells
    assert store_record.STORE_REMAP == "cells"
    assert commands.choices["store"].parse_args(["RUN", "--remap", "product"]).remap == "product"
    assert commands.choices["globe"].parse_args(["RUN", "--out", "T", "--remap", "product"]).remap == "product"
    with pytest.raises(SystemExit):
        commands.choices["store"].parse_args(["RUN", "--remap", "nearest"])


def test_the_mesh_cells_file_round_trips(tmp_path):
    from woof.hex import store_tiles

    lat = np.array([10.0, -20.5, 37.75])
    lon = np.array([-122.25, 0.0, 179.5])
    spacing = np.array([2.25, 15.0, 60.0])
    path = tmp_path / store_record.MESH_CELLS_FILE
    path.write_bytes(store_record.mesh_cells_bytes(lat, lon, spacing))
    assert path.read_bytes()[:8] == b"RWCELLS1" and path.stat().st_size == 16 + 20 * 3
    cells = store_tiles.read_mesh_cells(path)
    assert np.array_equal(cells["lat"], lat) and np.array_equal(cells["lon"], lon)
    assert np.allclose(cells["spacing_km"], spacing)
    path.write_bytes(path.read_bytes()[:-4])
    with pytest.raises(StoreError):
        store_tiles.read_mesh_cells(path)


# ------------------------------------------------------------------------------------------- the cell-centre file


def _toy_mesh(path: Path, n: int = 600, seed: int = 7, spacing_scale: float = 1.0, duals: bool = False) -> dict:
    """A mesh file with what the cell file reads: centres spread over the sphere (finer over one cap), six corners a
    cell at its own spacing, and each cell's six nearest cells as its neighbours. With ``duals``, also
    ``cellsOnVertex``: one triangle a cell (it and its two nearest), the other vertices rim vertices (no triangle)."""

    from netCDF4 import Dataset

    rng = np.random.default_rng(seed)
    p = rng.normal(size=(n, 3))
    # A finer patch: a third of the cells drawn toward one place.
    p[: n // 3] = p[: n // 3] * 0.15 + np.array([0.3, 0.5, 0.8])
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    d = p @ p.T
    order = np.argsort(-d, axis=1)
    neighbours = order[:, 1:7]
    spacing = np.arccos(np.clip(d[np.arange(n), order[:, 1]], -1, 1)) * spacing_scale
    east = np.cross(np.array([0.0, 0.0, 1.0]), p)
    east /= np.linalg.norm(east, axis=1, keepdims=True)
    north = np.cross(p, east)
    corners = np.zeros((n, 6, 3))
    for k in range(6):
        a = np.pi / 3 * k
        v = p + 0.6 * spacing[:, None] * (np.cos(a) * east + np.sin(a) * north)
        corners[:, k] = v / np.linalg.norm(v, axis=1, keepdims=True)
    with Dataset(str(path), "w", format="NETCDF3_64BIT_OFFSET") as nc:
        nc.createDimension("nCells", n)
        nc.createDimension("nVertices", 6 * n)
        nc.createDimension("maxEdges", 7)
        for name, column in (("xCell", 0), ("yCell", 1), ("zCell", 2)):
            nc.createVariable(name, "f8", ("nCells",))[:] = p[:, column]
        for name, column in (("xVertex", 0), ("yVertex", 1), ("zVertex", 2)):
            nc.createVariable(name, "f8", ("nVertices",))[:] = corners.reshape(-1, 3)[:, column]
        nc.createVariable("nEdgesOnCell", "i4", ("nCells",))[:] = 6
        voc = np.zeros((n, 7), dtype=np.int32)
        voc[:, :6] = np.arange(6 * n).reshape(n, 6) + 1
        nc.createVariable("verticesOnCell", "i4", ("nCells", "maxEdges"))[:] = voc
        coc = np.zeros((n, 7), dtype=np.int32)
        coc[:, :6] = neighbours + 1
        nc.createVariable("cellsOnCell", "i4", ("nCells", "maxEdges"))[:] = coc
        nc.createVariable("indexToCellID", "i4", ("nCells",))[:] = np.arange(1, n + 1)
        nc.createVariable("latCell", "f8", ("nCells",))[:] = np.arcsin(p[:, 2])
        nc.createVariable("lonCell", "f8", ("nCells",))[:] = np.arctan2(p[:, 1], p[:, 0])
        nc.createVariable("areaCell", "f8", ("nCells",))[:] = (np.sqrt(3) / 2) * spacing ** 2
        triangles = np.stack([np.arange(n), neighbours[:, 0], neighbours[:, 1]], axis=1)
        if duals:
            nc.createDimension("vertexDegree", 3)
            cov = np.zeros((6 * n, 3), dtype=np.int32)
            cov[:n] = triangles + 1
            nc.createVariable("cellsOnVertex", "i4", ("nVertices", "vertexDegree"))[:] = cov
        nc.sphere_radius = 1.0
    return {"p": p, "neighbours": neighbours, "corners": corners, "spacing": spacing, "triangles": triangles}


def _steps(neighbours: np.ndarray, start: int, most: int) -> dict[int, int]:
    seen = {start: 0}
    front = [start]
    for step in range(1, most + 1):
        following = []
        for a in front:
            for b in neighbours[a]:
                if int(b) not in seen:
                    seen[int(b)] = step
                    following.append(int(b))
        front = following
    return seen


def test_a_mesh_file_gives_the_cell_centres_of_every_cell_with_its_radius_and_rank(tmp_path):
    mesh = tmp_path / "toy.grid.nc"
    toy = _toy_mesh(mesh)
    out = tmp_path / "store" / mesh_centres.CENTRES_FILE
    summary = mesh_centres.write_centres(mesh, out)
    body = out.read_bytes()
    n = len(toy["p"])
    assert summary["cells"] == n and summary["mesh"] == "toy" and summary["bytes"] == len(body)
    assert len(body) == 64 + 20 * summary["tiles"] + 10 * n
    cells = mesh_centres.read_centres(out)
    assert cells["version"] == 2 and cells["name"] == "toy" and cells["cells"] == n
    # Every cell once, by its own id; its centre where the mesh has it, in the globe's axes (x to 90 E, y north,
    # z to 0 E), to the file's step (a 65535th of its tile's side).
    order = np.argsort(cells["id"])
    assert cells["id"][order].tolist() == list(range(1, n + 1))
    globe = np.stack([toy["p"][:, 1], toy["p"][:, 2], toy["p"][:, 0]], axis=1)
    off_km = np.arccos(np.clip(np.einsum("ij,ij->i", cells["vector"][order], globe), -1, 1)) * mesh_centres.EARTH_KM
    assert off_km.max() < 0.4, off_km.max()   # a level 0 tile's step is 0.15 km
    # A cell's radius covers its farthest corner, and no more than the file's step over it.
    corners = np.stack([toy["corners"][..., 1], toy["corners"][..., 2], toy["corners"][..., 0]], axis=-1)
    true_km = np.arccos(np.clip(np.einsum("ij,ikj->ik", globe, corners), -1, 1)).max(axis=1) * mesh_centres.EARTH_KM
    assert (cells["radius_km"][order] >= true_km).all()
    assert (cells["radius_km"][order] - true_km).max() < 0.5
    # A tile's own table row: the cells it lists, one after another, and a place on its face.
    first = 0
    for tile in cells["tiles"]:
        assert tile["first"] == first and tile["cells"] > 0 and 0 <= tile["level"] <= mesh_centres.MAX_LEVEL
        assert tile["face"] < 6 and tile["x"] < (1 << tile["level"]) and tile["y"] < (1 << tile["level"])
        first += tile["cells"]
    assert first == n
    # Barb ranks, checked along the mesh's own neighbour lists in the order they were chosen: a cell of rank j is at
    # least its stride (8, 4, 2 cells) from every cell of a lower rank and from every cell of its own rank chosen
    # before it, and every cell left for a higher rank is closer than that to one of them.
    rank = cells["rank"][order]
    assert np.array_equal(mesh_centres.barb_ranks(toy["neighbours"], np.full(n, 6)), rank)
    assert set(rank.tolist()) <= {0, 1, 2, 3} and (rank == 0).any() and (rank == 3).any()
    chosen = np.random.default_rng(mesh_centres.RANK_SEED).permutation(n).tolist()
    for j, stride in enumerate(mesh_centres.STRIDES):
        reach: set[int] = set()
        for c in np.flatnonzero(rank < j).tolist():
            reach.update(_steps(toy["neighbours"], c, stride - 1))
        for c in [c for c in chosen if rank[c] == j]:
            assert c not in reach, f"a rank {j} cell is fewer than {stride} steps from one chosen before it"
            reach.update(_steps(toy["neighbours"], c, stride - 1))
        assert all(c in reach for c in np.flatnonzero(rank > j).tolist())
    # The same mesh gives the same file, byte for byte, wherever it is made.
    mesh_centres.write_centres(mesh, tmp_path / "again.wcc")
    assert (tmp_path / "again.wcc").read_bytes() == body


def test_a_mesh_with_its_vertices_gives_version_3_with_the_dual_triangles(tmp_path):
    # The globe's contour lines from cells (site wx/duals.ts) read the mesh's dual triangles from the same file.
    from woof.hex import store_tiles

    plain, full = tmp_path / "plain" / "toy.grid.nc", tmp_path / "full" / "toy.grid.nc"
    plain.parent.mkdir()
    full.parent.mkdir()
    _toy_mesh(plain)
    toy = _toy_mesh(full, duals=True)
    n = len(toy["p"])
    v2 = mesh_centres.write_centres(plain, tmp_path / "v2.wcc")
    v3 = mesh_centres.write_centres(full, tmp_path / "v3.wcc")
    a, b = (tmp_path / "v2.wcc").read_bytes(), (tmp_path / "v3.wcc").read_bytes()
    assert v2["version"] == 2 and v3["version"] == 3 and v3["triangles"] == n and v3["bytes"] == len(b)
    # The cells' part is the version 2 file's, byte for byte, but for the version word: a version 2 reader reads it.
    assert b[:4] == a[:4] and b[8:len(a)] == a[8:] and b[len(a):len(a) + 4] == mesh_centres.TRIANGLES_MAGIC
    assert mesh_centres.whole_size(b[:64], b) == len(b) and mesh_centres.whole_size(b[:64], b[:-1]) == len(b)
    assert store_tiles._centres_whole(tmp_path / "v3.wcc", n) and not store_tiles._centres_whole(tmp_path / "v3.wcc", n + 1)
    (tmp_path / "cut.wcc").write_bytes(b[:-6])
    assert not store_tiles._centres_whole(tmp_path / "cut.wcc", n)
    with pytest.raises(mesh_centres.CentresError):
        mesh_centres.read_centres(tmp_path / "cut.wcc")
    back = mesh_centres.read_centres(tmp_path / "v3.wcc")
    assert back["version"] == 3 and back["cells"] == n
    # The triangles read back are the mesh's own (by cell id), each corner a cell of the file, every one wound
    # counter-clockwise seen from outside the Earth.
    tri = back["triangles"]
    assert tri.shape == (n, 3) and (tri >= 0).all()
    got = np.unique(np.sort(back["id"][tri] - 1, axis=1), axis=0)
    want = np.unique(np.sort(toy["triangles"], axis=1), axis=0)
    assert np.array_equal(got, want)
    p = back["vector"]
    assert (np.einsum("ij,ij->i", np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]]), p[tri[:, 0]]) > 0).all()
    # The same mesh gives the same file, byte for byte.
    mesh_centres.write_centres(full, tmp_path / "again.wcc")
    assert (tmp_path / "again.wcc").read_bytes() == b


@pytest.mark.skipif(not os.environ.get("HEX_CELL_FILE_REAL"),
                    reason="HEX_CELL_FILE_REAL=MESH.nc,REFERENCE.wcc names a real mesh and the file the globe page "
                           "reads (version 3, with the dual triangles, as the site's tools/atlas-mesh-cells.py writes it)")
def test_a_real_mesh_gives_the_file_the_globe_page_reads(tmp_path):
    mesh, reference = os.environ["HEX_CELL_FILE_REAL"].split(",")
    out = tmp_path / mesh_centres.CENTRES_FILE
    mesh_centres.write_centres(Path(mesh), out)
    assert out.read_bytes() == Path(reference).read_bytes()


def test_every_kept_store_holds_the_cell_file(tmp_path):
    convert, renderer = _exe(tmp_path / "rw_mpas_convert"), _exe(tmp_path / "rw_wrfbatch")
    mesh = tmp_path / "toy.grid.nc"
    _toy_mesh(mesh, n=200)
    views = [{"name": "global", "role": "globe", "inside": [-180, 180, -90, 90], "spacing_km": 60.0, "nx": 10,
              "ny": 5, "points": 50}]
    record = store_record.Record(tmp_path / "case", mesh=mesh, init=None, start="2026-11-23_18:00:00", case="case",
                                 convert_exe=convert, renderer_exe=renderer, views=views, cpu_threads=2)
    index = json.loads((record.root / "index.json").read_text())
    assert index["cell_file"] == "cells.wcc" and index["mesh_cells"] == store_record.MESH_CELLS_FILE
    head = mesh_centres.read_centres(record.root / "cells.wcc")
    assert head["cells"] == 200 and head["version"] == 2 and head["name"] == "toy"
    assert (record.root / store_record.MESH_CELLS_FILE).is_file()
    # Kept again, the file is left as it is.
    before = (record.root / "cells.wcc").stat().st_mtime_ns
    store_record.Record(tmp_path / "case", mesh=mesh, init=None, start="2026-11-23_18:00:00", case="case",
                        convert_exe=convert, renderer_exe=renderer, cpu_threads=2)
    assert (record.root / "cells.wcc").stat().st_mtime_ns == before


# ---------------------------------------------------------------------------------------------------- the tiles


def _plan():
    # The 18Z live mesh's own numbers, as its store's index keeps them (to the metre).
    return {"finest_km": 1.862, "background_km": 50.0, "views": [
        {"name": "global", "role": "globe", "inside": [-180.0, 180.0, -90.0, 90.0], "spacing_km": 44.4},
        {"name": "tier-9p3km", "role": "tier", "inside": [-130.0, -110.0, 30.0, 45.0], "spacing_km": 9.3,
         "cells_at_or_below_km": 9.5},
        {"name": "tier-1p9km-2", "role": "tier", "inside": [-124.0, -117.0, 33.0, 39.0], "spacing_km": 1.86,
         "cells_at_or_below_km": 2.328},
    ]}


def test_the_fine_areas_are_written_deep_enough_to_show_each_cell():
    from woof.hex import store_tiles

    plan = _plan()
    cells = {"lat": np.array([35.0, 36.0, 40.0, 0.0]), "lon": np.array([-120.0, -121.0, -112.0, 0.0]),
             "spacing_km": np.array([1.93, 2.25, 9.0, 50.0])}
    levels = store_tiles.plan_levels(plan, cells)
    assert store_tiles.fine_views(plan) == {"tier-1p9km-2"}
    assert levels["global"] == (0, 0)
    assert levels["tier-9p3km"] == (3, 3)
    # From the smallest cell in the fine box (1.93 km): the first level whose texel is a sixth of it or less.
    first, last = levels["tier-1p9km-2"]
    assert first == 5 and last == 7
    assert store_tiles.texel_km(last) <= 1.93 / 6 < store_tiles.texel_km(last - 1)
    # Finer cells there take it deeper (derived, not a fixed window).
    finer = dict(cells, spacing_km=np.array([0.95, 2.25, 9.0, 50.0]))
    assert store_tiles.plan_levels(plan, finer)["tier-1p9km-2"] == (5, 8)
    # Without the cells (a run drawn as before) every view writes its own level only.
    assert store_tiles.plan_levels(plan, None)["tier-1p9km-2"] == (5, 5)


def test_a_uniform_globe_cut_into_windows_writes_every_level_it_has():
    """The 20 km L127 globe's plan: a uniform mesh whose globe is cut into windows (two at the converter's side limit,
    eight with WOOF_HEX_KEEP_VIEW_POINTS) is written down to its own level in every window, as one window is, not
    left at level 0 as if it were a variable mesh's background."""
    from woof.hex import store_tiles

    one = {"views": [{"name": "global", "role": "globe", "inside": [-180.0, 180.0, -90.0, 90.0], "spacing_km": 13.9}]}
    two = {"views": [
        {"name": "global-1", "role": "globe", "inside": [-180.0, -0.0625, -90.0, 90.0], "spacing_km": 13.9},
        {"name": "global-2", "role": "globe", "inside": [-0.0625, 179.875, -90.0, 90.0], "spacing_km": 13.9},
    ]}
    level = store_tiles.base_level(13.9)
    assert level == 2
    assert store_tiles.plan_levels(one, None) == {"global": (0, level)}
    assert store_tiles.plan_levels(two, None) == {"global-1": (0, level), "global-2": (0, level)}
    # A variable mesh keeps its globe at level 0: its tiers write the finer levels.
    assert store_tiles.plan_levels(_plan(), None)["global"] == (0, 0)


def test_the_views_of_a_cut_globe_go_to_the_packer_with_the_boxes_they_are_read_in():
    """A store cut into windows of one level hands the packer the store's reader rule (each view and the box it is
    read in), so a texel two views wrote takes the reading view's value, not the later view's margin; a store of one
    such view hands nothing (a nest below its parent is not a window of the parent's level). Fails before: no boxes
    reached the packer, and 0.35 degree strips along the 20 km globe's seams showed margin values."""
    from woof.hex import store_tiles

    job = store_tiles.TileJob.__new__(store_tiles.TileJob)
    job.views = [{"name": "global-1", "inside": [-180.0, -0.0625, -90.0, 90.0]},
                 {"name": "global-2", "inside": [-0.0625, 179.875, -90.0, 90.0]},
                 {"name": "nest", "inside": [-100.0, -90.0, 30.0, 40.0]}]
    job.names = [v["name"] for v in job.views]
    job.levels = {"global-1": (0, 2), "global-2": (0, 2), "nest": (3, 5)}
    boxes = job.reader_boxes()
    assert boxes["rule"] == store_tiles.READER_RULE
    assert boxes["views"] == [{"name": "global-1", "inside": [-180.0, -0.0625, -90.0, 90.0]},
                              {"name": "global-2", "inside": [-0.0625, 179.875, -90.0, 90.0]}]
    job.views, job.names, job.levels = job.views[:1], job.names[:1], {"global-1": (0, 2)}
    assert job.reader_boxes() is None
    import inspect
    assert '"--inside"' in inspect.getsource(store_tiles.TileJob._tile_claimed)


def test_the_boxes_go_only_to_a_packer_that_reads_them(tmp_path):
    """The bundled packer of engine-bridges v0.7.0 predates ``pack --inside`` and ignores an unknown option without a
    word, so the job asks the packer's own bytes and hands the boxes only to a build that names the flag. Fails before
    the probe: the boxes went to every packer and the seam fix was taken as applied."""
    from woof.hex import store_tiles

    old, new = tmp_path / "old", tmp_path / "new"
    old.write_bytes(b"ELF pack --root DIR --grids --run-json")
    new.write_bytes(b"ELF pack --root DIR --grids --run-json --inside FILE")
    assert store_tiles.packer_reads_inside(new) is True
    assert store_tiles.packer_reads_inside(old) is False
    assert store_tiles.packer_reads_inside(tmp_path / "absent") is False
    import inspect
    assert "packer_reads_inside(self.packer)" in inspect.getsource(store_tiles.TileJob._tile_claimed)


def test_the_manifest_names_the_default_layer_only_when_asked():
    from woof.hex import store_tiles
    import inspect

    sig = inspect.signature(store_tiles.TileJob.__init__)
    assert "default_layer" in sig.parameters and sig.parameters["default_layer"].default is None
    src = inspect.getsource(store_tiles.TileJob.run_block)
    assert 'run["defaultLayer"] = self.default_layer' in src and "if self.default_layer:" in src
    assert store_tiles._job_kwargs(type("A", (), {"default_layer": "simulated_ir_satellite"})())["default_layer"] == \
        "simulated_ir_satellite"
    assert store_tiles._job_kwargs(type("A", (), {})())["default_layer"] is None


_FAKE_RENDERER = r'''#!{python}
# A stand-in rw_wrfbatch with the tile writer (it reads RW_TILES_DIR): lists products and writes one part a slug.
# FAKE_FAIL names view:hour pairs that always fail; FAKE_FAIL_ONCE names a folder of marks for pairs that fail once.
import json, os, pathlib, sys, time
args = sys.argv[1:]
def log(**more):
    with open({log!r}, "a") as f:
        f.write(json.dumps({{"args": args, "env": {{k: v for k, v in os.environ.items() if k.startswith(("RW_", "RAYON"))}}, **more}}) + "\n")
out = pathlib.Path(args[args.index("--out-dir") + 1]); out.mkdir(parents=True, exist_ok=True)
if "tiles" in os.environ.get("RW_OUTPUTS", "") and "RW_TILES_DIR" not in os.environ:
    print("RW_OUTPUTS names tiles: RW_TILES_DIR is required", file=sys.stderr)   # as the real renderer stops
    sys.exit(101)
stored = json.loads(pathlib.Path(args[args.index("--from-import") + 1]).read_text())["stored_slots"]
if "--list-products" in args:
    log(listing=True)
    # A windowed product is listed as drawable only once a stored hour closes its window, as the renderer lists it.
    window = "renderable" if max(stored) >= 6 else "blocked"
    for row in ("2m_temperature\tdirect\trenderable", "qpf_6h\twindowed\t" + window, "var:wrf_mpas_cape\tvar\trenderable",
                "sbecape\theavy\trenderable", "aod_550\tdirect\tmissing"):
        print("PRODUCT\t" + row + "\t\t")
    sys.exit(0)
hour = stored[int(args[args.index("--frames") + 1])]
domain = os.environ["RW_TILES_DOMAIN"].split(":")[0]
root = pathlib.Path(os.environ["RW_TILES_DIR"])
log(drawn=f"{{domain}}:{{hour}}")
time.sleep(float(os.environ.get("FAKE_DRAW_SECONDS", "0")))
pair = f"{{domain}}:{{hour}}"
once = os.environ.get("FAKE_FAIL_ONCE")
if pair in os.environ.get("FAKE_FAIL", "").split(",") or (
        once and pair in os.environ.get("FAKE_FAIL_ONCE_PAIRS", "").split(",")
        and not (pathlib.Path(once) / pair.replace(":", "-")).exists()):
    if once:
        (pathlib.Path(once) / pair.replace(":", "-")).write_text("failed once")
    sys.stderr.write(f"FAILED tiles {{root}}/parts: no space left on device\n")
    sys.exit(1)
for slug in args[args.index("--products") + 1].split(","):
    if f"{{domain}}:{{slug}}" in os.environ.get("FAKE_NO_VALUE", "").split(","):
        continue    # no value anywhere on this view: the renderer writes no part, and succeeds
    if slug == "qpf_6h" and hour < 6:
        print(f"SKIPPED {{slug}}: the 6 h window closes at F006")
        continue
    part = root / "parts" / slug / f"{{hour:03d}}" / f"{{domain}}.part"
    part.parent.mkdir(parents=True, exist_ok=True)
    part.write_bytes(b"\0\0\0\0")
    (root / "receipts").mkdir(exist_ok=True)
    (root / "style").mkdir(exist_ok=True)
    style = {{"kind": "fill", "drawn_at": hour}}
    row = {{"slug": slug, "planes": {{"fill": slug}}}}
    if os.environ.get("FAKE_TITLES"):
        # As the real renderer titles a map: "<title> (<the view's grid label>)", the first view to write wins.
        title = slug + " (" + ("Globe 33 km" if domain == "global" else "Tier 9.3 km") + ")"
        style.update(title=title, label=title)
        row["title"] = title
        time.sleep(0.05 if domain == "global" else 0.0)
    if not (root / "style" / f"{{slug}}.json").exists():
        (root / "style" / f"{{slug}}.json").write_text(json.dumps(style))
    (root / "products").mkdir(exist_ok=True)
    if not (root / "products" / f"{{slug}}.json").exists():
        (root / "products" / f"{{slug}}.json").write_text(json.dumps(row))
'''

_FAKE_PACKER = r'''#!{python}
# A stand-in rw_wxtiles pack: one .wpk a plane-hour under <root>/planes, and the manifest the real one writes.
import json, pathlib, sys
args = sys.argv[1:]
root = pathlib.Path(args[args.index("--root") + 1])
run = json.loads(pathlib.Path(args[args.index("--run-json") + 1]).read_text())
with open({log!r}, "a") as f:
    f.write(json.dumps({{"grids": args[args.index("--grids") + 1], "run": run}}) + "\n")
planes, hours = {{}}, set()
for p in sorted((root / "parts").iterdir()):
    sizes, ends = {{}}, {{}}
    for h in sorted(p.iterdir()):
        body = b"WPK1" + bytes(4 + len(list(h.iterdir())))
        target = root / "planes" / p.name / f"{{h.name}}.wpk"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(body)
        sizes[str(int(h.name))], ends[str(int(h.name))] = len(body), 8
        hours.add(int(h.name))
    planes[p.name] = {{"kind": "fill", "blend": "value", "delta": "word", "style": f"style/{{p.name}}.json",
                      "levels": [0, 3], "bgEnd": ends, "bytes": sizes, "marks": False}}
products = [json.loads(q.read_text()) for q in sorted((root / "products").glob("*.json"))]
(root / "manifest.json").write_text(json.dumps({{
    "schema": "woof-wxtiles/1", "run": run, "hours": sorted(hours), "pyramid": {{"scheme": "cube-equiangular"}},
    "planes": planes, "products": products, "bytes": sum(sum(r["bytes"].values()) for r in planes.values())}}))
print("PACKED")
'''


def _fake_cells_store(tmp_path: Path, renderer: Path, *, remap: str = "cells", hours=(0, 6),
                      cell_file: bool = True, mesh: Path | None = None) -> Path:
    store = tmp_path / "out" / "live" / "store"
    plan = _plan()
    for view in plan["views"]:
        run = store / view["name"] / "wrf" / "local_20261123180000_incremental_record"
        run.mkdir(parents=True)
        (run / "run.json").write_text(json.dumps({"hours": {str(h): {"variables": ["t2"]} for h in hours}}))
        (store / view["name"] / "import.json").write_text(json.dumps({"stored_slots": list(hours)}))
    index = {"schema": store_record.SCHEMA, "case": "live", "simulation_start": "2026-11-23_18:00:00",
             "label": "hex_live", "plan": plan, "renderer": {"path": str(renderer), "sha256": "x"},
             "mesh": {"path": str(mesh or tmp_path / "absent.grid.nc"), "cells": 705794, "finest_km": 1.862,
                      "background_km": 50.0},
             "converter": {"remap": remap}, "views": {}, "not_kept": []}
    (store / "index.json").write_text(json.dumps(index))
    (store / store_record.MESH_CELLS_FILE).write_bytes(store_record.mesh_cells_bytes(
        np.array([35.0, 36.0, 40.0, 0.0]), np.array([-120.0, -121.0, -112.0, 0.0]), np.array([1.93, 2.25, 9.0, 50.0])))
    if cell_file:
        centres = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.6, 0.0, 0.8]])
        body, _ = mesh_centres.centres_bytes(centres, np.array([1.2, 1.4, 5.0, 30.0]), np.array([1, 2, 3, 4]), "live",
                                             np.array([0, 3, 3, 3]))
        (store / "cells.wcc").write_bytes(body)
    return store


class _Engines:
    """The stand-in renderer and packer, their logs, and a kept store to tile."""

    def __init__(self, tmp_path: Path, monkeypatch, **store):
        from woof.hex import store_tiles

        self.tiles = store_tiles
        self.log, self.pack_log = tmp_path / "renderer.log", tmp_path / "pack.log"
        (tmp_path / "bin").mkdir()
        self.renderer = _exe(tmp_path / "bin" / "rw_wrfbatch",
                             _FAKE_RENDERER.format(python=sys.executable, log=str(self.log)))
        _exe(tmp_path / "bin" / "rw_wxtiles", _FAKE_PACKER.format(python=sys.executable, log=str(self.pack_log)))
        self.store = _fake_cells_store(tmp_path, self.renderer, **store)
        basemap = tmp_path / "basemap"
        basemap.mkdir()
        monkeypatch.setattr(store_tiles.render_door, "resolve_basemap_dir", lambda exe, explicit: basemap)
        self.run, self.out = tmp_path / "out", tmp_path / "tiles"

    def draws(self) -> list[dict]:
        if not self.log.is_file():
            return []
        return [row for row in map(json.loads, self.log.read_text().splitlines()) if "drawn" in row]

    def drawn(self) -> list[str]:
        return sorted(row["drawn"] for row in self.draws())

    def manifest(self) -> dict:
        return json.loads((self.out / "manifest.json").read_text())


posix = pytest.mark.skipif(os.name != "posix", reason="the stand-in renderer is a script with a shebang")


@posix
def test_one_command_tiles_a_kept_cycle_cell_for_cell_with_its_cell_file(tmp_path, monkeypatch):
    e = _Engines(tmp_path, monkeypatch)
    summary = e.tiles.tile_store(e.run, out=e.out, cpu_threads=8)
    manifest = e.manifest()
    # The manifest says the tiles are the mesh's cells, each its own value, and names the mesh's cell file, which is
    # beside it: the page needs both to draw each cell to its outline, and neither is a hand step.
    run = manifest["run"]
    assert run["meshCells"] is True and run["cellValues"] == "cells" and run["cells"] == "cells.wcc"
    assert (e.out / "cells.wcc").read_bytes() == (e.store / "cells.wcc").read_bytes()
    assert run["start"] == "2026-11-23T18:00:00Z" and run["route"] == "hex"
    assert run["mesh"] == {"cells": 705794, "finestKm": 1.862, "backgroundKm": 50.0} and run["complete"] is True
    # The renderer's table less the generic var: planes and the heavy family; every view packed, coarsest first.
    assert summary["products"] == ["2m_temperature", "qpf_6h"], summary
    packs = [json.loads(line) for line in e.pack_log.read_text().splitlines()]
    assert len(packs) == 2 and all(p["grids"] == "global,tier-9p3km?,tier-1p9km-2?" for p in packs)
    # Every view-hour drawn with the store's own mesh cells, the fine area down to level 7.
    draws = e.draws()
    assert len(draws) == 6
    assert all(d["env"]["RW_TILES_CELLS"] == str(e.store / store_record.MESH_CELLS_FILE) for d in draws)
    domains = {d["env"]["RW_TILES_DOMAIN"] for d in draws}
    assert domains == {"global:0-0", "tier-9p3km:3-3", "tier-1p9km-2:5-7"}, domains
    assert all(d["env"]["RW_OUTPUTS"] == "tiles" for d in draws)
    # A windowed product goes through the same path: packed from its window's end, not refused.
    assert sorted(manifest["planes"]["qpf_6h"]["bytes"]) == ["6"]
    assert sorted(manifest["planes"]["2m_temperature"]["bytes"]) == ["0", "6"]
    assert (e.out / "planes" / "qpf_6h" / "006.wpk").is_file() and not (e.out / "planes" / "qpf_6h" / "000.wpk").exists()
    assert manifest["bytes"] == sum(sum(row["bytes"].values()) for row in manifest["planes"].values())
    assert [p["slug"] for p in manifest["products"]] == ["2m_temperature", "qpf_6h"]
    assert not summary["failed"] and summary["not_packed"] == [] and summary["hours_drawn"] == [0, 6]
    # Every hour has its marker, and the manifest lists exactly those hours.
    assert manifest["hours"] == manifest["hoursWhole"] == [0, 6]
    for hour in (0, 6):
        marker = json.loads((e.out / "hours" / f"{hour:03d}.json").read_text())
        assert marker["whole"] is True and marker["hour"] == hour and marker["views"] == ["global", "tier-9p3km", "tier-1p9km-2"]
    # The receipt and the work are in the folder's private state, which the site never serves; nothing a browser can
    # fetch names this machine's paths.
    assert (e.out / ".tiles" / "TILES.json").is_file() and not (e.out / "TILES.json").exists()
    assert not list((e.out / ".tiles" / "lanes").iterdir()) and not list((e.out / ".tiles" / "claims").iterdir())
    assert not list((e.out / ".tiles").glob("catalog-*"))
    for path in e.out.rglob("*"):
        if path.is_file() and ".tiles" not in path.relative_to(e.out).parts and path.suffix == ".json":
            assert str(tmp_path) not in path.read_text(), path


@posix
def test_an_older_interpolated_store_is_tiled_by_cell_and_says_so(tmp_path, monkeypatch):
    e = _Engines(tmp_path, monkeypatch, remap="product", cell_file=False)
    summary = e.tiles.tile_store(e.run, out=e.out, cpu_threads=4, products="2m_temperature", hours="6")
    run = e.manifest()["run"]
    assert run["meshCells"] is True and run["cellValues"] == "interpolated"
    # No cell centres with the store and no mesh on this machine: the tiles are whole without them, and it is said.
    assert "cells" not in run and not (e.out / "cells.wcc").exists()
    assert summary["cell_centres"]["file"] is None and "not on this machine" in summary["cell_centres"]["why"]
    # Not every hour of the store was asked for: more may come.
    assert run["complete"] is False and e.manifest()["hours"] == [6]


@posix
def test_a_store_kept_before_the_cell_file_gets_one_from_its_mesh(tmp_path, monkeypatch):
    e = _Engines(tmp_path, monkeypatch, cell_file=False)
    mesh = tmp_path / "toy.grid.nc"
    _toy_mesh(mesh, n=150)
    index = json.loads((e.store / "index.json").read_text())
    index["mesh"]["path"] = str(mesh)
    (e.store / "index.json").write_text(json.dumps(index))
    e.tiles.tile_store(e.run, out=e.out, cpu_threads=4, products="2m_temperature")
    assert e.manifest()["run"]["cells"] == "cells.wcc"
    assert mesh_centres.read_centres(e.out / "cells.wcc")["cells"] == 150
    assert not (e.store / "cells.wcc").exists()  # the store itself is not written


@posix
def test_an_hour_is_listed_only_when_every_view_of_it_is_drawn(tmp_path, monkeypatch):
    e = _Engines(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_FAIL", "tier-9p3km:6")
    summary = e.tiles.tile_store(e.run, out=e.out, cpu_threads=8)
    manifest = e.manifest()
    assert manifest["hours"] == manifest["hoursWhole"] == [0] and manifest["run"]["complete"] is False
    assert sorted(manifest["planes"]) == ["2m_temperature"] and sorted(manifest["planes"]["2m_temperature"]["bytes"]) == ["0"]
    # Nothing of the hour that failed is in the folder: no plane file, no marker.
    assert not list(e.out.glob("planes/*/006.wpk")) and not (e.out / "hours" / "006.json").exists()
    assert len(summary["failed"]) == 1 and summary["failed"][0].startswith("tier-9p3km f006: ")
    # The view that failed was drawn once more before the hour was given up.
    assert e.drawn().count("tier-9p3km:6") == 2 and e.drawn().count("global:6") == 1
    # The command says so by its exit status.
    assert e.tiles._ok(summary) is False
    # Once the view draws, the same command makes the hour whole and leaves hour 0 as it is.
    monkeypatch.delenv("FAKE_FAIL")
    before = len(e.draws())
    summary = e.tiles.tile_store(e.run, out=e.out, cpu_threads=8)
    assert e.manifest()["hours"] == [0, 6] and summary["hours_left_as_they_were"] == [0] and summary["hours_drawn"] == [6]
    assert len(e.draws()) - before == 3 and e.tiles._ok(summary) and e.manifest()["run"]["complete"] is True


@posix
def test_a_plane_with_no_value_on_a_finer_view_stays_on_the_globe(tmp_path, monkeypatch):
    e = _Engines(tmp_path, monkeypatch)
    # 2 m temperature has no value anywhere on the finest view (as 850 hPa has none under a mountain mesh's fine
    # area): the plane is packed from the views that hold it, and named; nothing failed.
    monkeypatch.setenv("FAKE_NO_VALUE", "tier-1p9km-2:2m_temperature")
    summary = e.tiles.tile_store(e.run, out=e.out, cpu_threads=8)
    assert e.manifest()["hours"] == [0, 6] and sorted(e.manifest()["planes"]["2m_temperature"]["bytes"]) == ["0", "6"]
    assert summary["packed_without_a_view"] == ["2m_temperature f000: no value on tier-1p9km-2",
                                                "2m_temperature f006: no value on tier-1p9km-2"]
    assert not summary["failed"] and summary["not_packed"] == [] and e.tiles._ok(summary)
    # A plane the whole-Earth view did not write is not packed: there would be nothing under the finer views.
    monkeypatch.setenv("FAKE_NO_VALUE", "global:2m_temperature")
    summary = e.tiles.tile_store(e.run, out=tmp_path / "t2", cpu_threads=8)
    manifest = json.loads((tmp_path / "t2" / "manifest.json").read_text())
    assert sorted(manifest["planes"]) == ["qpf_6h"] and manifest["hours"] == [6]
    assert summary["not_packed"] == ["2m_temperature f000: not written on global", "2m_temperature f006: not written on global"]


@posix
def test_a_view_hour_that_fails_once_is_drawn_again_and_the_hour_is_whole(tmp_path, monkeypatch):
    e = _Engines(tmp_path, monkeypatch)
    marks = tmp_path / "once"
    marks.mkdir()
    monkeypatch.setenv("FAKE_FAIL_ONCE", str(marks))
    monkeypatch.setenv("FAKE_FAIL_ONCE_PAIRS", "global:6")
    summary = e.tiles.tile_store(e.run, out=e.out, cpu_threads=8)
    assert e.manifest()["hours"] == [0, 6] and not summary["failed"]
    assert summary["redrawn"] == ["global f006"]
    assert json.loads((e.out / "hours" / "006.json").read_text())["redrawn"] == ["global"]


@posix
def test_two_workers_never_draw_one_hour_at_once(tmp_path, monkeypatch):
    e = _Engines(tmp_path, monkeypatch)
    claims = e.out / ".tiles" / "claims"
    (claims / "f006").mkdir(parents=True)
    # Another worker on this machine, alive, has hour 6.
    (claims / "f006" / "owner.json").write_text(json.dumps({"host": __import__("socket").gethostname(),
                                                            "pid": os.getpid(), "started": time.time()}))
    job = e.tiles.TileJob(e.run, out=e.out, cpu_threads=8)
    job.prepare()
    held = job.tile_hour(6)
    assert held == {"hour": 6, "state": "claimed"} and "tier-9p3km:6" not in e.drawn()
    # Its claim is left alone.
    assert (claims / "f006" / "owner.json").is_file()
    # A worker that died leaves a claim: the hour is taken over.
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    (claims / "f006" / "owner.json").write_text(json.dumps({"host": __import__("socket").gethostname(), "pid": gone.pid,
                                                            "started": time.time()}))
    assert job.tile_hour(6)["state"] == "whole" and not (claims / "f006").exists()
    # A claim from another machine is taken over only once it is old.
    (claims / "f000").mkdir()
    (claims / "f000" / "owner.json").write_text(json.dumps({"host": "another-machine", "pid": 1, "started": time.time()}))
    assert job.tile_hour(0)["state"] == "claimed"
    (claims / "f000" / "owner.json").write_text(json.dumps({"host": "another-machine", "pid": 1,
                                                            "started": time.time() - e.tiles.CLAIM_STALE_SECONDS - 1}))
    assert job.tile_hour(0)["state"] == "whole"
    job.close()
    # Two workers at once on one folder: each hour is drawn by one of them, once.
    other = tmp_path / "tiles2"
    monkeypatch.setenv("FAKE_DRAW_SECONDS", "0.2")
    before = len(e.draws())
    results = []
    threads = [threading.Thread(target=lambda: results.append(e.tiles.tile_store(e.run, out=other, cpu_threads=8)))
               for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 2 and len(e.draws()) - before == 6, e.drawn()
    assert json.loads((other / "manifest.json").read_text())["hours"] == [0, 6]
    assert sorted(h for r in results for h in r["hours_drawn"]) == [0, 6]


@posix
def test_a_reader_of_the_manifest_never_sees_an_hour_without_its_files(tmp_path, monkeypatch):
    e = _Engines(tmp_path, monkeypatch)
    seen = []
    write = e.tiles.render_door.atomic_write_text

    def checked(path, text):
        if Path(path).name == "manifest.json":
            manifest = json.loads(text)
            for plane, row in manifest["planes"].items():
                for hour in row["bytes"]:
                    file = e.out / "planes" / plane / f"{int(hour):03d}.wpk"
                    assert file.is_file() and file.stat().st_size == row["bytes"][hour], (plane, hour)
                    assert int(hour) in manifest["hoursWhole"]
                assert (e.out / row["style"]).is_file()
            for hour in manifest["hoursWhole"]:
                assert json.loads((e.out / "hours" / f"{hour:03d}.json").read_text())["whole"] is True
            assert (e.out / manifest["run"]["cells"]).is_file()
            seen.append(manifest["hours"])
        write(path, text)

    monkeypatch.setattr(e.tiles.render_door, "atomic_write_text", checked)
    e.tiles.tile_store(e.run, out=e.out, cpu_threads=8)
    assert seen[0] in ([0], [6]) and seen[-1] == [0, 6]
    # Drawn again, an hour leaves the manifest before its files are changed and comes back when it is whole again.
    seen.clear()
    e.tiles.tile_store(e.run, out=e.out, cpu_threads=8, hours="6", again=True)
    assert seen[0] == [0] and seen[-1] == [0, 6]
    # An hour drawn again brings its own style; one drawn once keeps the first.
    assert json.loads((e.out / "style" / "2m_temperature.json").read_text())["drawn_at"] == 6
    # A drawing again that fails takes nothing away: the hour as it was is whole, and is listed again.
    seen.clear()
    monkeypatch.setenv("FAKE_FAIL", "global:6")
    before = (e.out / "planes" / "2m_temperature" / "006.wpk").stat().st_mtime_ns
    summary = e.tiles.tile_store(e.run, out=e.out, cpu_threads=8, hours="6", again=True)
    assert seen[0] == [0] and seen[-1] == [0, 6] and len(summary["failed"]) == 1 and not e.tiles._ok(summary)
    assert (e.out / "planes" / "2m_temperature" / "006.wpk").stat().st_mtime_ns == before
    assert json.loads((e.out / "hours" / "006.json").read_text())["whole"] is True


@posix
def test_the_same_command_again_draws_nothing(tmp_path, monkeypatch):
    e = _Engines(tmp_path, monkeypatch)
    e.tiles.tile_store(e.run, out=e.out, cpu_threads=8)
    stamp = (e.out / "manifest.json").stat().st_mtime_ns
    before = len(e.draws())
    summary = e.tiles.tile_store(e.run, out=e.out, cpu_threads=8)
    assert len(e.draws()) == before and summary["hours_left_as_they_were"] == [0, 6] and summary["hours_drawn"] == []
    # The manifest is not written again when nothing changed: a page does not read it again for nothing.
    assert (e.out / "manifest.json").stat().st_mtime_ns == stamp
    # Other products are another drawing of every hour.
    summary = e.tiles.tile_store(e.run, out=e.out, cpu_threads=8, products="2m_temperature")
    assert summary["hours_drawn"] == [0, 6] and sorted(e.manifest()["planes"]) == ["2m_temperature"]
    assert not (e.out / "planes" / "qpf_6h" / "006.wpk").exists()


def _add_hour(store: Path, hour: int) -> None:
    for view in _plan()["views"]:
        path = store / view["name"] / "import.json"
        slots = json.loads(path.read_text())["stored_slots"]
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"stored_slots": [*slots, hour]}))
        os.replace(tmp, path)


@posix
def test_a_live_run_is_tiled_hour_by_hour_as_its_store_gets_them(tmp_path, monkeypatch):
    e = _Engines(tmp_path, monkeypatch, hours=(0,))
    seen: list[list[int]] = []

    def arrive():
        # The keeper: two more hours, each after the page could have read the hour before; then the forecast's end.
        for hour in (1, 2):
            deadline = time.time() + 20
            while time.time() < deadline and not ((e.out / "manifest.json").is_file()
                                                  and hour - 1 in e.manifest()["hours"]):
                time.sleep(0.02)
            seen.append(e.manifest()["hours"])
            _add_hour(e.store, hour)
        index = json.loads((e.store / "index.json").read_text())
        index["forecast"] = {"state": "completed", "hours_on_disk": [0, 1, 2]}
        tmp = e.store / "index.json.tmp"
        tmp.write_text(json.dumps(index))
        os.replace(tmp, e.store / "index.json")

    keeper = threading.Thread(target=arrive)
    keeper.start()
    summary = e.tiles.follow_store(e.run, out=e.out, cpu_threads=8, products="2m_temperature", poll_seconds=0.05)
    keeper.join()
    # Each hour was on the globe before the next arrived, and the run ends whole and says it is complete.
    assert seen == [[0], [0, 1]]
    manifest = e.manifest()
    assert manifest["hours"] == manifest["hoursWhole"] == [0, 1, 2]
    assert manifest["run"]["complete"] is True and manifest["run"]["forecastHours"] == 2
    assert summary["followed"] is True and summary["ended_because"] == "the forecast ended" and e.tiles._ok(summary)
    assert e.drawn() == sorted(f"{v['name']}:{h}" for v in _plan()["views"] for h in (0, 1, 2))


@posix
def test_a_live_run_gains_its_windowed_products_as_their_windows_close(tmp_path, monkeypatch):
    e = _Engines(tmp_path, monkeypatch, hours=(0,))

    def arrive():
        deadline = time.time() + 20
        while time.time() < deadline and not (e.out / "manifest.json").is_file():
            time.sleep(0.02)
        _add_hour(e.store, 6)
        index = json.loads((e.store / "index.json").read_text())
        index["forecast"] = {"state": "completed", "hours_on_disk": [0, 6]}
        tmp = e.store / "index.json.tmp"
        tmp.write_text(json.dumps(index))
        os.replace(tmp, e.store / "index.json")

    keeper = threading.Thread(target=arrive)
    keeper.start()
    summary = e.tiles.follow_store(e.run, out=e.out, cpu_threads=8, poll_seconds=0.05)
    keeper.join()
    manifest = e.manifest()
    # At the first hour only 2 m temperature could be drawn; the 6 h rain came with the hour that closes its window.
    assert manifest["hours"] == [0, 6] and sorted(manifest["planes"]) == ["2m_temperature", "qpf_6h"]
    assert sorted(manifest["planes"]["qpf_6h"]["bytes"]) == ["6"] and summary["products"] == ["2m_temperature", "qpf_6h"]
    # The finished run's own command finds both hours as it would have drawn them, and draws nothing.
    before = len(e.draws())
    again = e.tiles.tile_store(e.run, out=e.out, cpu_threads=8)
    assert len(e.draws()) == before and again["hours_left_as_they_were"] == [0, 6]


@posix
def test_a_followed_hour_that_cannot_be_drawn_is_named_and_the_rest_go_on(tmp_path, monkeypatch):
    e = _Engines(tmp_path, monkeypatch, hours=(0, 1, 2))
    index = json.loads((e.store / "index.json").read_text())
    index["forecast"] = {"state": "died", "hours_on_disk": [0, 1, 2]}
    (e.store / "index.json").write_text(json.dumps(index))
    monkeypatch.setenv("FAKE_FAIL", "global:1")
    summary = e.tiles.follow_store(e.run, out=e.out, cpu_threads=8, products="2m_temperature", poll_seconds=0.02)
    assert e.manifest()["hours"] == [0, 2] and list(summary["given_up"]) == ["1"]
    assert e.manifest()["run"]["complete"] is False and not e.tiles._ok(summary)


@posix
def test_one_command_takes_a_kept_run_to_the_folder_the_site_lists(tmp_path, monkeypatch):
    import argparse

    e = _Engines(tmp_path, monkeypatch)
    commands = argparse.ArgumentParser().add_subparsers(dest="command")
    store_record.add_store_parsers(commands)
    args = commands.choices["globe"].parse_args([str(e.run), "--tiles-root", str(tmp_path / "site-tiles"),
                                                 "--cpu-threads", "8"])
    assert args.handler(args) == 0
    # The folder is named by the run's start, as the globe site lists a run.
    folder = tmp_path / "site-tiles" / "2026112318"
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["hours"] == [0, 6] and manifest["run"]["cells"] == "cells.wcc" and (folder / "cells.wcc").is_file()
    # Neither a folder nor a root: refused by name.
    args = commands.choices["globe"].parse_args([str(e.run)])
    assert args.handler(args) == 2


@posix
def test_a_tile_folder_holds_one_run(tmp_path, monkeypatch):
    e = _Engines(tmp_path, monkeypatch)
    e.tiles.tile_store(e.run, out=e.out, cpu_threads=8, products="2m_temperature")
    before = e.manifest()
    # Another run started at the same hour (another case of the same start) is not drawn into this folder.
    index = json.loads((e.store / "index.json").read_text())
    index["case"] = "another-run"
    (e.store / "index.json").write_text(json.dumps(index))
    draws = len(e.draws())
    with pytest.raises(StoreError, match="holds the tiles of another run .hex-live"):
        e.tiles.tile_store(e.run, out=e.out, cpu_threads=8, products="2m_temperature")
    assert len(e.draws()) == draws and e.manifest() == before
    # The same run under the id it was first given is the same run.
    e.tiles.tile_store(e.run, out=e.out, cpu_threads=8, products="2m_temperature", run_id="hex-live")
    # A run keeps the name it was given when the command is run again without one.
    index["case"] = "live"
    (e.store / "index.json").write_text(json.dumps(index))
    e.tiles.tile_store(e.run, out=e.out, cpu_threads=8, products="2m_temperature", run_name="The 18 UTC cycle", again=True)
    assert e.manifest()["run"]["name"] == "The 18 UTC cycle"
    e.tiles.tile_store(e.run, out=e.out, cpu_threads=8, products="2m_temperature", again=True)
    assert e.manifest()["run"]["name"] == "The 18 UTC cycle"


def test_the_redraw_door_and_its_own_commands_draw_tiles():
    import argparse

    from woof.hex.store_tiles import _job_kwargs as store_tiles_kwargs

    commands = argparse.ArgumentParser().add_subparsers(dest="command")
    store_record.add_store_parsers(commands)
    args = commands.choices["redraw"].parse_args(["RUN", "--tiles", "--out", "T"])
    assert args.tiles and not args.no_cells and not args.again
    args = commands.choices["tiles"].parse_args(["RUN", "--out", "T", "--hours", "0-6"])
    assert args.hours == "0-6" and args.products is None and not args.follow
    args = commands.choices["tiles"].parse_args(["RUN", "--out", "T", "--follow", "--until-hour", "12"])
    assert args.follow and args.until_hour == 12
    args = commands.choices["globe"].parse_args(["RUN", "--out", "T", "--follow"])
    assert args.follow and not args.no_keep and args.remap is None
    # The cell centres are written unless refused; the centre-read levels are asked for, never the default.
    assert not args.no_cell_centres and not args.centre_read
    assert store_tiles_kwargs(args)["cell_centres"] is True and store_tiles_kwargs(args)["centre_read"] is False
    args = commands.choices["tiles"].parse_args(["RUN", "--out", "T", "--centre-read"])
    assert args.centre_read and store_tiles_kwargs(args)["centre_read"] is True
    args = commands.choices["redraw"].parse_args(["RUN", "--tiles", "--out", "T", "--no-cell-centres", "--centre-read"])
    assert args.no_cell_centres and args.centre_read


# ------------------------------------------------------------------ the cell centres, and the centre-read levels


def _sphere_cells(n: int, seed: int = 7):
    """n cell centres on the sphere (unit vectors in the globe's axes), each with a radius in km."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v, rng.uniform(0.5, 70.0, size=n)


def test_the_cell_centre_file_round_trips():
    from woof.hex import mesh_centres

    centre, radius = _sphere_cells(4000)
    ids = np.arange(1, len(centre) + 1)
    rank = np.arange(len(centre)) % 4
    body, summary = mesh_centres.centres_bytes(centre, radius, ids, "a_mesh_name", rank)
    assert body[:4] == b"WCC1" and summary["cells"] == 4000
    assert len(body) == 64 + 20 * summary["tiles"] + 10 * 4000


def test_the_cell_centre_file_reads_back_every_cell(tmp_path):
    from woof.hex import mesh_centres

    centre, radius = _sphere_cells(4000)
    ids = np.arange(1, len(centre) + 1)
    rank = np.arange(len(centre)) % 4
    body, summary = mesh_centres.centres_bytes(centre, radius, ids, "a_mesh_name", rank)
    path = tmp_path / mesh_centres.CENTRES_FILE
    path.write_bytes(body)
    back = mesh_centres.read_centres(path)
    assert back["version"] == 2 and back["name"] == "a_mesh_name" and back["cells"] == 4000
    assert len(back["tiles"]) == summary["tiles"]
    order = np.argsort(back["id"])
    assert np.array_equal(back["id"][order], ids)
    # Each centre comes back within a 65535th of its tile's side, and its radius covers the cell (never under it).
    moved_km = np.arcsin(np.linalg.norm(np.cross(back["vector"][order], centre), axis=1)) * mesh_centres.EARTH_KM
    side_km = np.zeros(4000)
    for tile in back["tiles"]:
        side_km[tile["first"]:tile["first"] + tile["cells"]] = mesh_centres.FACE_KM / (1 << tile["level"])
    assert np.all(moved_km <= side_km[order] / 65535.0 * 1.5 + 1e-4)
    assert np.all(back["radius_km"][order] >= radius) and np.all(back["radius_km"][order] <= radius * 1.01 + 0.5)
    assert np.array_equal(back["rank"][order], rank)
    # A tile holds its cells under a level set by their size: small cells deep, large ones shallow.
    by_level = {t["level"] for t in back["tiles"]}
    assert min(by_level) <= 2 and max(by_level) == mesh_centres.MAX_LEVEL
    path.write_bytes(body[:-3])
    with pytest.raises(mesh_centres.CentresError):
        mesh_centres.read_centres(path)
    # A mesh coarser than the coarsest tile is refused by name, not written wrong.
    with pytest.raises(mesh_centres.CentresError, match="14 bits"):
        mesh_centres.centres_bytes(centre[:12], np.full(12, 4000.0), ids[:12], "icosahedron", rank[:12])


def test_barb_ranks_are_nested_whole_cell_strides():
    from woof.hex import mesh_centres

    # A ring of 96 cells, each with two neighbours: steps along the ring are steps between cells.
    n = 96
    near = np.stack([(np.arange(n) - 1) % n, (np.arange(n) + 1) % n, np.full(n, -1)], axis=1)
    rank = mesh_centres.barb_ranks(near, np.full(n, 2))
    assert np.array_equal(rank, mesh_centres.barb_ranks(near, np.full(n, 2)))  # one mesh, one answer

    def gaps(mask):
        at = np.flatnonzero(mask)
        return np.diff(np.r_[at, at[0] + n])

    assert gaps(rank == 0).min() >= 8
    assert gaps(rank <= 1).min() >= 4
    assert gaps(rank <= 2).min() >= 2
    assert (rank == 3).any() and (rank == 0).any()


def test_centre_read_writes_a_fine_area_only_as_deep_as_the_centre_read_needs():
    from woof.hex import store_tiles

    plan = _plan()
    cells = {"lat": np.array([35.0, 36.0, 40.0, 0.0]), "lon": np.array([-120.0, -121.0, -112.0, 0.0]),
             "spacing_km": np.array([1.93, 2.25, 9.0, 50.0])}
    # The default is untouched: six texels across the smallest cell.
    assert store_tiles.plan_levels(plan, cells)["tier-1p9km-2"] == (5, 7)
    levels = store_tiles.plan_levels(plan, cells, centre_read=True)
    # 1.93 km cells: the view's own level 5 (1.22 km texels) already puts each cell's centre texel inside the cell.
    assert levels["tier-1p9km-2"] == (5, 5) and levels["global"] == (0, 0) and levels["tier-9p3km"] == (3, 3)
    last = levels["tier-1p9km-2"][1]
    assert store_tiles.texel_km(last) * 2 ** 0.5 <= 1.93 < store_tiles.texel_km(last - 1) * 2 ** 0.5
    finer = dict(cells, spacing_km=np.array([0.95, 2.25, 9.0, 50.0]))
    assert store_tiles.plan_levels(plan, finer, centre_read=True)["tier-1p9km-2"] == (5, 6)


@posix
def test_the_one_command_writes_the_cell_centres_and_names_them(tmp_path, monkeypatch):
    # A store kept before the centres were written with it, whose mesh is on this machine.
    mesh = tmp_path / "live.grid.nc"
    mesh.write_bytes(b"CDF")
    e = _Engines(tmp_path, monkeypatch, cell_file=False, mesh=mesh)
    asked = []

    def write(mesh_path, out):
        asked.append((Path(mesh_path), Path(out)))
        Path(out).write_bytes(b"WCC1")
        return {"file": str(out), "cells": 4, "tiles": 1, "bytes": 4}

    monkeypatch.setattr(mesh_centres, "write_centres", write)
    domains = lambda: {d["env"]["RW_TILES_DOMAIN"] for d in e.draws()}  # noqa: E731
    summary = e.tiles.tile_store(e.run, out=e.out, cpu_threads=8, products="2m_temperature", hours="6")
    manifest = e.manifest()
    assert asked == [(mesh, e.out / "cells.wcc")] and (e.out / "cells.wcc").read_bytes() == b"WCC1"
    assert manifest["run"]["cells"] == "cells.wcc" and summary["run"]["cells"] == "cells.wcc"
    assert summary["cell_centres"]["cells"] == 4 and summary["centre_read"] is False
    assert "tier-1p9km-2:5-7" in domains()
    # Refused by word: no file, no name in the manifest, the tiles as before.
    out2 = tmp_path / "tiles2"
    summary = e.tiles.tile_store(e.run, out=out2, cpu_threads=8, products="2m_temperature", hours="6",
                                 cell_centres=False)
    assert "cells" not in json.loads((out2 / "manifest.json").read_text())["run"] and not (out2 / "cells.wcc").exists()
    assert summary["cell_centres"] == {"file": None, "why": "not asked (--no-cell-centres)"}
    # The centre-read levels: the fine area at its own level only, with the cell centres beside the manifest.
    e.log.write_text("")
    out3 = tmp_path / "tiles3"
    summary = e.tiles.tile_store(e.run, out=out3, cpu_threads=8, products="2m_temperature", hours="6",
                                 centre_read=True)
    assert domains() == {"global:0-0", "tier-9p3km:3-3", "tier-1p9km-2:5-5"}, domains()
    assert summary["centre_read"] is True and json.loads((out3 / "manifest.json").read_text())["run"]["cells"] == "cells.wcc"
    # Centre-read tiles are not drawn right without the cell centres: asked for without them, nothing is drawn.
    with pytest.raises(StoreError, match="centre"):
        e.tiles.tile_store(e.run, out=tmp_path / "tiles4", cpu_threads=8, products="2m_temperature", hours="6",
                           centre_read=True, cell_centres=False)
    assert not (tmp_path / "tiles4" / "manifest.json").exists()
    # A cell-centre file that cannot be written leaves the default tiles whole, and the receipt names the cause.
    def broken(mesh_path, out):
        raise OSError("no space left")

    monkeypatch.setattr(mesh_centres, "write_centres", broken)
    out5 = tmp_path / "tiles5"
    summary = e.tiles.tile_store(e.run, out=out5, cpu_threads=8, products="2m_temperature", hours="6")
    assert summary["cell_centres"]["file"] is None and "no space left" in summary["cell_centres"]["why"]
    assert "cells" not in json.loads((out5 / "manifest.json").read_text())["run"]
    # And under --centre-read it stops, since those tiles need the centres.
    with pytest.raises(StoreError, match="could not be written"):
        e.tiles.tile_store(e.run, out=tmp_path / "tiles6", cpu_threads=8, products="2m_temperature", hours="6",
                           centre_read=True)


# ------------------------------------------------------------------------------- a folder made by an older writer
# THE BREAKAGE THESE PIN (18Z cycle, 26 Nov 2026): the cell file gained the dual triangles (version 3); a folder tiled
# before kept its version 2 file and the hours drawn beside it, and nothing redrew them until a retile was remembered.


def _as_version_2(v3: bytes) -> bytes:
    """The file the writer before version 3 made from the same mesh: the cells' part alone, under version 2."""

    import struct

    head = v3[:4] + struct.pack("<I", 2) + v3[8:64]
    return head + v3[64:mesh_centres.whole_size(head)]


def _wcc_version(path: Path) -> int:
    """The version word of a cell-centre file."""

    import struct

    return struct.unpack_from("<I", Path(path).read_bytes(), 4)[0]


def _strip_stamps(out: Path) -> None:
    """The hour markers as the writer before the stamp left them: no ``format``."""

    for path in (out / "hours").glob("*.json"):
        doc = json.loads(path.read_text())
        doc.pop("format", None)
        path.write_text(json.dumps(doc, sort_keys=True))


def _older_writer_store(tmp_path: Path, monkeypatch, **store):
    mesh = tmp_path / "live.grid.nc"
    _toy_mesh(mesh, n=150, duals=True)
    e = _Engines(tmp_path, monkeypatch, cell_file=False, mesh=mesh, **store)
    index = json.loads((e.store / "index.json").read_text())
    index["mesh"]["cells"] = 150
    index["forecast"] = {"state": "completed", "hours_on_disk": list(store.get("hours", (0, 6)))}
    (e.store / "index.json").write_text(json.dumps(index))
    return e, mesh


@posix
def test_a_folder_beside_an_older_cell_file_is_tiled_again_by_itself(tmp_path, monkeypatch, capsys):
    e, _mesh = _older_writer_store(tmp_path, monkeypatch)
    e.tiles.tile_store(e.run, out=e.out, cpu_threads=8)
    v3 = (e.out / "cells.wcc").read_bytes()
    assert _wcc_version(e.out / "cells.wcc") == 3
    # The folder as the writer before version 3 left it: a version 2 cell file, markers with no stamp.
    (e.out / "cells.wcc").write_bytes(_as_version_2(v3))
    assert _wcc_version(e.out / "cells.wcc") == 2
    _strip_stamps(e.out)
    before = len(e.draws())
    capsys.readouterr()
    summary = e.tiles.tile_store(e.run, out=e.out, cpu_threads=8)
    # Without being asked: the cell file is written again, every hour it holds is drawn again, and it says so once.
    assert (e.out / "cells.wcc").read_bytes() == v3
    assert summary["hours_drawn"] == [0, 6] and len(e.draws()) - before == 6
    assert summary["cell_file_before"] == 2 and sorted(summary["drawn_again_older_writer"]) == ["0", "6"]
    said = [line for line in capsys.readouterr().out.splitlines() if "older writer" in line]
    assert len(said) == 1 and "cells.wcc version 2 rewritten as version 3" in said[0], said
    assert e.manifest()["hours"] == e.manifest()["hoursWhole"] == [0, 6] and e.manifest()["run"]["cells"] == "cells.wcc"
    for hour in (0, 6):
        marker = json.loads((e.out / "hours" / f"{hour:03d}.json").read_text())
        assert marker["format"]["cellFile"] == 3 and marker["format"]["tiles"] == e.tiles.TILES_FORMAT
    # Current now: the same command draws nothing and says nothing.
    before = len(e.draws())
    summary = e.tiles.tile_store(e.run, out=e.out, cpu_threads=8)
    assert len(e.draws()) == before and summary["hours_drawn"] == [] and summary["hours_left_as_they_were"] == [0, 6]
    assert "older writer" not in capsys.readouterr().out
    # A new tile packer, or a new tile format: every hour is made again by it.
    packer = tmp_path / "bin" / "rw_wxtiles"
    packer.write_text(packer.read_text() + "# rebuilt\n")
    summary = e.tiles.tile_store(e.run, out=e.out, cpu_threads=8)
    assert summary["hours_drawn"] == [0, 6] and set(summary["drawn_again_older_writer"].values()) == {
        "another rw_wxtiles packed it"}
    current = e.tiles.TILES_FORMAT
    monkeypatch.setattr(e.tiles, "TILES_FORMAT", current + 1)
    summary = e.tiles.tile_store(e.run, out=e.out, cpu_threads=8)
    assert summary["hours_drawn"] == [0, 6] and f"tile format {current}" in summary["drawn_again_older_writer"]["0"]
    monkeypatch.setattr(e.tiles, "TILES_FORMAT", current)
    # A folder the writer before the stamp made beside a current cell file is current: left alone.
    out = tmp_path / "tiles-current"
    e.tiles.tile_store(e.run, out=out, cpu_threads=8)
    _strip_stamps(out)
    before = len(e.draws())
    summary = e.tiles.tile_store(e.run, out=out, cpu_threads=8)
    assert len(e.draws()) == before and summary["hours_left_as_they_were"] == [0, 6]
    assert summary["drawn_again_older_writer"] == {}


@posix
def test_a_store_with_an_older_cell_file_tiles_with_the_current_one(tmp_path, monkeypatch):
    e, mesh = _older_writer_store(tmp_path, monkeypatch)
    mesh_centres.write_centres(mesh, tmp_path / "v3.wcc")
    v3 = (tmp_path / "v3.wcc").read_bytes()
    (e.store / "cells.wcc").write_bytes(_as_version_2(v3))
    summary = e.tiles.tile_store(e.run, out=e.out, cpu_threads=8, products="2m_temperature")
    # The folder gets the writer's own file from the mesh, not the store's older one (the store is the keeper's).
    assert (e.out / "cells.wcc").read_bytes() == v3 and summary["cell_centres"]["version"] == 3
    assert "version 2" in summary["cell_centres"]["from"]
    assert _wcc_version(e.store / "cells.wcc") == 2


def test_the_keeper_writes_an_older_cell_file_again(tmp_path, capsys):
    convert, renderer = _exe(tmp_path / "rw_mpas_convert"), _exe(tmp_path / "rw_wrfbatch")
    mesh = tmp_path / "toy.grid.nc"
    _toy_mesh(mesh, n=200, duals=True)
    views = [{"name": "global", "role": "globe", "inside": [-180, 180, -90, 90], "spacing_km": 60.0, "nx": 10,
              "ny": 5, "points": 50}]
    keep = dict(mesh=mesh, init=None, start="2026-11-23_18:00:00", case="case", convert_exe=convert,
                renderer_exe=renderer, cpu_threads=2)
    record = store_record.Record(tmp_path / "case", views=views, **keep)
    v3 = (record.root / "cells.wcc").read_bytes()
    assert _wcc_version(record.root / "cells.wcc") == 3
    (record.root / "cells.wcc").write_bytes(_as_version_2(v3))
    capsys.readouterr()
    store_record.Record(tmp_path / "case", **keep)
    assert (record.root / "cells.wcc").read_bytes() == v3
    assert "cells.wcc version 2 rewritten as version 3" in capsys.readouterr().out
    # Current: left as it is.
    stamp = (record.root / "cells.wcc").stat().st_mtime_ns
    store_record.Record(tmp_path / "case", **keep)
    assert (record.root / "cells.wcc").stat().st_mtime_ns == stamp


@posix
def test_a_followed_folder_made_by_an_older_writer_is_made_again(tmp_path, monkeypatch, capsys):
    e, _mesh = _older_writer_store(tmp_path, monkeypatch, hours=(0, 1))
    e.tiles.tile_store(e.run, out=e.out, cpu_threads=8, products="2m_temperature")
    v3 = (e.out / "cells.wcc").read_bytes()
    (e.out / "cells.wcc").write_bytes(_as_version_2(v3))
    _strip_stamps(e.out)
    before = len(e.draws())
    capsys.readouterr()
    summary = e.tiles.follow_store(e.run, out=e.out, cpu_threads=8, products="2m_temperature", poll_seconds=0.02)
    assert (e.out / "cells.wcc").read_bytes() == v3 and len(e.draws()) - before == 6
    assert summary["ended_because"] == "the forecast ended" and e.tiles._ok(summary)
    assert sorted(summary["drawn_again_older_writer"]) == ["0", "1"]
    assert sum("older writer" in line for line in capsys.readouterr().out.splitlines()) == 1
    assert all(json.loads((e.out / "hours" / f"{h:03d}.json").read_text())["format"]["cellFile"] == 3 for h in (0, 1))


@posix
def test_unstamped_hours_in_a_folder_that_held_no_cell_file_are_left_alone(tmp_path, monkeypatch, capsys):
    # The 18Z retile (26 Nov 2026): a follow started on an empty folder while a command of the older code wrote hours
    # into it; those hours carry no stamp, and the folder held no cell file when the follow began.
    e, _mesh = _older_writer_store(tmp_path, monkeypatch)
    e.tiles.tile_store(e.run, out=e.out, cpu_threads=8)
    v3 = (e.out / "cells.wcc").read_bytes()
    _strip_stamps(e.out)
    (e.out / "cells.wcc").unlink()
    before = len(e.draws())
    capsys.readouterr()
    summary = e.tiles.tile_store(e.run, out=e.out, cpu_threads=8)
    assert len(e.draws()) == before and summary["hours_left_as_they_were"] == [0, 6]
    assert summary["drawn_again_older_writer"] == {} and "older writer" not in capsys.readouterr().out
    assert (e.out / "cells.wcc").read_bytes() == v3


def test_a_fill_coded_in_another_ladder_than_the_folders_style_is_named(tmp_path):
    """The renderer fits isobaric temperature ladders to each grid's field; one style per plane is served, so an hour
    coded in another ladder is read on the page in the folder's ladder. Fails before: nothing said so (the 300 hPa
    temperature of the variable mesh's F003 was coded on four ladders across seven views, 27 Nov 2026)."""

    from woof.hex import store_tiles

    job = store_tiles.TileJob.__new__(store_tiles.TileJob)
    job.out = tmp_path / "out"
    (job.out / "style").mkdir(parents=True)
    fill = {"kind": "fill", "edges": [-70.0, -69.9375, -29.0], "coding": {"type": "band", "s": 3}}
    (job.out / "style" / "t300.json").write_text(json.dumps(fill))
    (job.out / "style" / "t500.json").write_text(json.dumps(dict(fill, edges=[-50.0, -49.9375, -9.0])))
    lane = tmp_path / "lane"
    (lane / "style").mkdir(parents=True)
    (lane / "style" / "t300.json").write_text(json.dumps(dict(fill, edges=[-65.0, -64.9375, -24.0], title="F003")))
    (lane / "style" / "t500.json").write_text(json.dumps(dict(fill, edges=[-50.0, -49.9375, -9.0], title="F003")))
    ladders: list[str] = []
    job._install(lane, "003", replace_style=False, ladders=ladders)
    assert ladders == ["t300 f003: coded -65.0..-24.0, the folder's style -70.0..-29.0"], ladders
    # The folder's style stays the one the earlier hours were coded in.
    assert json.loads((job.out / "style" / "t300.json").read_text())["edges"][0] == -70.0


def test_the_tile_follow_wakes_when_the_store_writes_an_hour(tmp_path):
    """Plan builder C, work 2: the tile follow wakes within a look (2 s) of the keeper writing the store's index, not
    after a fixed 30 s sleep (15 s of wait an hour on average, every hour of a live run). Fails before: there was no
    wake; the follow slept poll_seconds whatever the store did."""

    from woof.hex import store_tiles

    store = tmp_path / "store"
    store.mkdir()
    (store / "index.json").write_text("{}")
    t0 = time.monotonic()
    writer = threading.Timer(0.3, lambda: (store / "index.json").write_text('{"hours": [0]}'))
    writer.start()
    assert store_tiles.wait_for_store(store, 30.0) is True
    waited = time.monotonic() - t0
    writer.join()
    assert waited < 0.3 + store_tiles.STORE_LOOK_SECONDS + 1.0, waited
    # Nothing written: it waits its longest and says so.
    t0 = time.monotonic()
    assert store_tiles.wait_for_store(store, 0.2) is False and time.monotonic() - t0 >= 0.2

    class Ended:
        def poll(self):
            return 0

    t0 = time.monotonic()
    assert store_tiles.wait_for_store(store, 30.0, keeper=Ended()) is False
    assert time.monotonic() - t0 < store_tiles.STORE_LOOK_SECONDS + 1.0


# ------------------------------------------------------------------- globe-keep values check fixes (27 Nov 2026)


def _globe_args(argv: list[str]):
    import argparse

    commands = argparse.ArgumentParser().add_subparsers(dest="command")
    store_record.add_store_parsers(commands)
    return commands.choices["globe"].parse_args(argv)


def _say_forecast(store: Path, **forecast) -> None:
    index = json.loads((store / "index.json").read_text())
    index["forecast"] = forecast
    (store / "index.json").write_text(json.dumps(index))


@posix
def test_globe_finishes_a_store_a_killed_keep_left_short_and_calls_it_complete_only_when_whole(tmp_path, monkeypatch):
    """Values check fix 5: after a keep killed at 3 of 7 hours, `woof hex globe` saw a store, kept nothing, tiled 3
    hours and wrote complete=true. Fails before: the keep ran only when there was no store, and complete was read from
    the store's hours alone. Now the keep always runs on a forecast folder (kept hours are skipped), and the run is
    complete only when the store holds every hour the forecast wrote."""

    e = _Engines(tmp_path, monkeypatch)
    _say_forecast(e.store, state="died", hours_on_disk=[0, 3, 6])
    keeps = []
    monkeypatch.setattr(e.tiles, "_has_histories", lambda run: True)
    monkeypatch.setattr(e.tiles.sr, "run_store", lambda args: keeps.append(args) or 1)
    args = _globe_args([str(e.run), "--out", str(e.out), "--cpu-threads", "8"])
    assert args.handler(args) == 0
    assert len(keeps) == 1 and keeps[0].after_forecast, keeps
    assert e.manifest()["hours"] == [0, 6] and e.manifest()["run"]["complete"] is False
    # A store or case folder with no histories is tiled as it stands, with no keep.
    monkeypatch.setattr(e.tiles, "_has_histories", lambda run: False)
    _say_forecast(e.store, state="completed", hours_on_disk=[0, 6])
    assert args.handler(args) == 0 and len(keeps) == 1
    assert e.manifest()["run"]["complete"] is True


@posix
def test_globe_refuses_a_missing_packer_before_it_keeps_anything(tmp_path, monkeypatch, capsys):
    """Values check fix 7: a missing rw_wxtiles was found only after the keep (24 s at 60 km), as a raw "[Errno 2]".
    Fails before: the packer was not looked for until the first hour was packed."""

    e = _Engines(tmp_path, monkeypatch)
    keeps = []
    monkeypatch.setattr(e.tiles, "_has_histories", lambda run: True)
    monkeypatch.setattr(e.tiles.sr, "run_store", lambda args: keeps.append(args) or 0)
    args = _globe_args([str(e.run), "--out", str(e.out), "--tiles-exe", str(tmp_path / "gone" / "rw_wxtiles")])
    assert args.handler(args) == 2
    said = capsys.readouterr().err
    assert not keeps and "rw_wxtiles" in said and "Errno" not in said, said
    assert not (e.out / "manifest.json").exists()


@posix
def test_a_follow_stopped_at_the_forecasts_last_hour_is_complete(tmp_path, monkeypatch):
    """Values check fix 9: `--follow --until-hour N` with F00N the run's last hour wrote complete=false. Fails before.
    Stopped at an hour before the end of a forecast still running, it is not complete."""

    e = _Engines(tmp_path, monkeypatch, hours=(0, 1, 2))
    _say_forecast(e.store, state="completed", hours_on_disk=[0, 1, 2])
    summary = e.tiles.follow_store(e.run, out=e.out, cpu_threads=8, products="2m_temperature", poll_seconds=0.02,
                                   until_hour=2)
    assert summary["ended_because"] == "F002 is whole" and e.manifest()["run"]["complete"] is True
    other = tmp_path / "tiles-running"
    _say_forecast(e.store, state="running", hours_on_disk=[0, 1, 2])
    e.tiles.follow_store(e.run, out=other, cpu_threads=8, products="2m_temperature", poll_seconds=0.02, until_hour=1)
    assert json.loads((other / "manifest.json").read_text())["run"]["complete"] is False


@posix
def test_a_multi_view_folders_titles_name_no_view(tmp_path, monkeypatch):
    """Values check fix 8: every view's draw writes the hour's product rows and styles and the first to write won, so a
    7-view folder's layer names said "Tier 19 km", "Tier 4.8 km" or "Globe 33 km" from one run to the next. Fails
    before: the titles carried whichever view wrote first. Now a folder of several views titles each layer with the
    map's own title."""

    monkeypatch.setenv("FAKE_TITLES", "1")
    e = _Engines(tmp_path, monkeypatch)
    e.tiles.tile_store(e.run, out=e.out, cpu_threads=8, products="2m_temperature")
    titles = [row.get("title") for row in e.manifest()["products"]]
    assert titles == ["2m_temperature"], titles
    style = json.loads((e.out / "style" / "2m_temperature.json").read_text())
    assert style["title"] == style["label"] == "2m_temperature" and style["kind"] == "fill", style
    for hour in (0, 6):
        marker = json.loads((e.out / "hours" / f"{hour:03d}.json").read_text())
        assert [row.get("title") for row in marker["products"]] == ["2m_temperature"]
    # The rule on its own: a member's title too, and a title with no view label is left as it is.
    lane = tmp_path / "lane"
    (lane / "style").mkdir(parents=True)
    (lane / "style" / "p.json").write_text(json.dumps({"title": "Gusts (Domain 3.0 km), 24 h", "label": "Gusts"}))
    rows = {"products": [{"slug": "p", "title": "Gusts (Tier 2.3 km)",
                          "planes": {"members": [{"title": "Member (Globe 54 km)"}]}}]}
    e.tiles.one_title_for_every_view(lane, rows)
    assert json.loads((lane / "style" / "p.json").read_text()) == {"title": "Gusts, 24 h", "label": "Gusts"}
    assert rows["products"][0]["title"] == "Gusts" and rows["products"][0]["planes"]["members"][0]["title"] == "Member"


# ------------------------------------------------------------------------- named globe product profiles (27 Nov 2026)

#: The published set of the 20 km, 127-level globe demo: the ten first layers less the four replaced, plus the six
#: chart rows, in the order they were judged.
_DEMO_SET = ["simulated_ir_satellite", "precipitable_water", "2m_temperature", "2m_dewpoint",
             "10m_wind_speed_and_direction", "total_qpf", "composite_reflectivity", "850mb_temperature_height_winds",
             "500mb_temperature_height_winds", "sbcape", "mslp_10m_wind_speed", "500mb_height_wind_speed",
             "300mb_height_wind_speed", "250mb_height_wind_speed", "500mb_cyclonic_vorticity_height_winds",
             "2m_temperature_mslp_isobars"]


def test_the_demo_profile_is_the_published_set_of_the_20km_demo():
    from woof.hex import store_tiles

    row = store_tiles.globe_profile("globe-demo")
    assert row["products"] == _DEMO_SET and len(row["products"]) == 16
    assert row["default_layer"] == "simulated_ir_satellite" and row["leave_out_blank_fills"] is True
    # Vapour transport is out, and so are the four layers the chart rows replace, each with its reason.
    for slug in ("ivt_column", "mslp_10m_winds", "500mb_height_winds", "250mb_height_winds",
                 "500mb_absolute_vorticity_height_winds", "olr"):
        assert slug not in row["products"] and row["left_out"][slug]
    assert "chart rows" in row["needs"] and "--inside" in row["needs"]


def _profiles(tmp_path: Path, monkeypatch, rows: dict) -> None:
    from woof.hex import store_tiles

    table = tmp_path / "globe-profiles.json"
    table.write_text(json.dumps({"schema": store_tiles.GLOBE_PROFILES_SCHEMA, "profiles": rows}))
    monkeypatch.setattr(store_tiles, "GLOBE_PROFILES_TABLE", table)


_OPT_IN_ROW = "chart_row\tdirect\trenderable\t\topt-in named only"


@posix
def test_a_profile_draws_exactly_its_list_and_opens_on_its_layer(tmp_path, monkeypatch):
    e = _Engines(tmp_path, monkeypatch)
    # A renderer row drawn only when named (the chart rows' kind): never in the table, drawn when a profile names it.
    e.renderer.write_text(e.renderer.read_text().replace('"aod_550\\tdirect\\tmissing"',
                                                         f'"aod_550\\tdirect\\tmissing", "{_OPT_IN_ROW.encode("unicode_escape").decode()}"'))
    _profiles(tmp_path, monkeypatch, {"demo": {"products": ["qpf_6h", "chart_row", "2m_temperature"],
                                               "default_layer": "chart_row"}})
    summary = e.tiles.tile_store(e.run, out=e.out, cpu_threads=8, profile="demo")
    assert summary["products"] == ["qpf_6h", "chart_row", "2m_temperature"], summary
    manifest = e.manifest()
    assert sorted(p["slug"] for p in manifest["products"]) == ["2m_temperature", "chart_row", "qpf_6h"]
    assert manifest["run"]["defaultLayer"] == "chart_row"
    assert {d["args"][d["args"].index("--products") + 1] for d in e.draws()} == {"qpf_6h,chart_row,2m_temperature"}
    # The same store with no profile: the renderer's table, the opt-in row left out, no default layer.
    other = tmp_path / "tiles-default"
    summary = e.tiles.tile_store(e.run, out=other, cpu_threads=8)
    assert summary["products"] == ["2m_temperature", "qpf_6h"], summary
    assert "defaultLayer" not in json.loads((other / "manifest.json").read_text())["run"]
    # An explicit --default-layer wins over the profile's.
    third = tmp_path / "tiles-layer"
    e.tiles.tile_store(e.run, out=third, cpu_threads=8, profile="demo", default_layer="qpf_6h")
    assert json.loads((third / "manifest.json").read_text())["run"]["defaultLayer"] == "qpf_6h"


@posix
def test_a_profile_naming_a_product_the_renderer_does_not_list_is_refused_by_name(tmp_path, monkeypatch):
    e = _Engines(tmp_path, monkeypatch)
    _profiles(tmp_path, monkeypatch, {"demo": {"products": ["2m_temperature", "mslp_10m_wind_speed"],
                                               "needs": "a renderer with the chart rows"}})
    with pytest.raises(StoreError, match=r"globe profile demo: mslp_10m_wind_speed: not in the renderer's product "
                                         r"list.*\(the profile needs a renderer with the chart rows\)"):
        e.tiles.tile_store(e.run, out=e.out, cpu_threads=8, profile="demo")
    assert e.draws() == [] and not (e.out / "manifest.json").exists()
    # Through the front door: refused by name, exit 2, nothing drawn.
    args = _globe_args([str(e.run), "--out", str(e.out), "--profile", "demo", "--cpu-threads", "8"])
    monkeypatch.setattr(e.tiles, "_has_histories", lambda run: False)
    assert args.handler(args) == 2 and e.draws() == []


@posix
def test_an_unknown_profile_or_one_beside_products_is_refused_before_the_keep(tmp_path, monkeypatch, capsys):
    e = _Engines(tmp_path, monkeypatch)
    _profiles(tmp_path, monkeypatch, {"demo": {"products": ["2m_temperature"]}})
    keeps = []
    monkeypatch.setattr(e.tiles, "_has_histories", lambda run: True)
    monkeypatch.setattr(e.tiles.sr, "run_store", lambda args: keeps.append(args) or 0)
    args = _globe_args([str(e.run), "--out", str(e.out), "--profile", "nosuch"])
    assert args.handler(args) == 2 and not keeps
    assert "no globe profile 'nosuch': the profiles are demo" in capsys.readouterr().err
    args = _globe_args([str(e.run), "--out", str(e.out), "--profile", "demo", "--products", "2m_temperature"])
    assert args.handler(args) == 2 and not keeps
    assert "give --profile or --products, not both" in capsys.readouterr().err
    with pytest.raises(StoreError, match="not both"):
        e.tiles.tile_store(e.run, out=e.out, cpu_threads=8, profile="demo", products="qpf_6h")


def test_a_profile_row_that_is_not_whole_is_refused_by_name(tmp_path, monkeypatch):
    from woof.hex import store_tiles

    for rows, said in (({"a": {"products": ["x", "x"]}}, "globe profile a names x twice"),
                       ({"a": {"products": ["all"]}}, "globe profile a names 'all'"),
                       ({"a": {"products": []}}, "globe profile a: its products are not a list"),
                       ({"a": {"products": ["x"], "default_layer": "y"}}, "its default layer y is not one of"),
                       ({"a": {"products": ["x"], "left_out": {"x": "why"}}}, "both draws and leaves out x")):
        _profiles(tmp_path, monkeypatch, rows)
        with pytest.raises(StoreError, match=said):
            store_tiles.globe_profile("a")


def test_default_runs_take_no_profile_and_every_tile_door_takes_one(monkeypatch):
    import argparse

    from woof.hex import store_tiles

    commands = argparse.ArgumentParser().add_subparsers(dest="command")
    store_record.add_store_parsers(commands)
    for argv in (["globe", "RUN", "--out", "T"], ["tiles", "RUN", "--out", "T"], ["redraw", "RUN", "--tiles", "--out", "T"]):
        args = commands.choices[argv[0]].parse_args(argv[1:])
        kw = store_tiles._job_kwargs(args)
        assert kw["profile"] is None and kw["products"] is None and kw["default_layer"] is None, argv
        args = commands.choices[argv[0]].parse_args([*argv[1:], "--profile", "globe-demo"])
        assert store_tiles._job_kwargs(args)["profile"] == "globe-demo"
    # The redraw door hands its profile and default layer to the tile path, as tiles and globe do.
    seen = []
    monkeypatch.setattr(store_tiles, "run_tiles", lambda ns: seen.append(ns) or 0)
    monkeypatch.setattr(store_record, "find_store", lambda run: Path(run))
    monkeypatch.setattr(store_record, "read_index", lambda store: {})
    args = commands.choices["redraw"].parse_args(["RUN", "--tiles", "--out", "T", "--profile", "globe-demo",
                                                  "--default-layer", "sbcape"])
    args.handler(args)
    assert seen and seen[0].profile == "globe-demo" and seen[0].default_layer == "sbcape"


def test_globe_takes_a_run_folder_and_reads_its_forecast_folder(tmp_path):
    """``woof hex globe RUN`` on a door's run folder: the frames are in RUN/forecast. Fails before: the store door
    refused "holds no ... history.*.nc frame". A forecast folder, or a folder with frames of its own, is used as is."""
    from woof.hex import store_tiles as st
    run = tmp_path / "run"
    (run / "forecast").mkdir(parents=True)
    (run / "forecast" / "history.2026-11-26_18.00.00.nc").write_bytes(b"")
    assert st.forecast_folder(run) == run / "forecast"
    assert st.forecast_folder(run / "forecast") == run / "forecast"
    (run / "history.2026-11-26_18.00.00.nc").write_bytes(b"")
    assert st.forecast_folder(run) == run
    assert st.forecast_folder(tmp_path / "empty") == tmp_path / "empty"
