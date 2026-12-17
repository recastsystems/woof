"""A hex work folder moved or copied after its stages ran still gives its mesh receipt (WOOF-RDA 1.2.7).

The hex stages record absolute paths in mesh/mesh-rows.json. On the 1.2.7 release machine the Georgia work folder,
copied there from the node that built it, was refused: "ERROR: missing grid_nc: <the old path>" (the recorded path
of the node). `woof rda mesh-receipt` now reads each recorded file under the work folder given first, and keeps the
recorded path as the fallback.
"""
from __future__ import annotations

import json
import shutil
import sys

import netCDF4 as nc
import numpy as np

from woof_rda.obs import mesh_receipt

STEM = "point-n33.50w83.50-3000m-r540km-cull"


def _folder(root, *, grid_at=None):
    """A work folder whose rows record absolute paths into itself (or the grid at ``grid_at``)."""
    work = root / "regional_rrfs"
    mesh = work / "mesh"
    (mesh / f"{STEM}.lbc").mkdir(parents=True)
    grid = grid_at or mesh / f"{STEM}.grid.nc"
    grid.parent.mkdir(parents=True, exist_ok=True)
    grid.write_bytes(b"grid" * 10)
    static = mesh / f"{STEM}.static.nc"
    static.write_bytes(b"static" * 10)
    row = {"name": "q3.120.148296.n33.50w83.50", "kind": "generated-cull",
           "grid": str(grid), "grid_bytes": grid.stat().st_size,
           "static": str(static), "static_bytes": static.stat().st_size}
    (mesh / "mesh-rows.json").write_text(json.dumps({"schema": "x", "rows": [row]}))
    for h in range(4):
        (mesh / f"{STEM}.lbc" / f"lbc.2026-12-10_0{3 + h}.00.00.nc").write_bytes(b"x")
    (work / "init").mkdir()
    with nc.Dataset(str(work / "init" / "init.nc"), "w") as ds:
        for d, n in (("nCells", 3), ("nEdges", 4), ("nVertLevels", 2), ("Time", 1), ("StrLen", 64)):
            ds.createDimension(d, n)
        ds.createVariable("xtime", "S1", ("Time", "StrLen"))[0, :] = np.array(list("2026-12-10_03:00:00".ljust(64)),
                                                                              dtype="S1")
    return work


def _run(argv):
    old = sys.argv
    try:
        sys.argv = ["woof-rda mesh-receipt", *argv]
        return mesh_receipt.main()
    finally:
        sys.argv = old


def test_a_moved_folder_reads_its_own_files(tmp_path, capsys):
    work = _folder(tmp_path / "node")
    moved = tmp_path / "box" / "workspace" / "g540"
    moved.parent.mkdir(parents=True)
    shutil.move(str(work), str(moved))
    out = tmp_path / "receipt.json"
    assert _run(["--work-dir", str(moved), "--out", str(out)]) == 0
    rec = json.loads(out.read_text())
    assert rec["grid_nc"] == str((moved / "mesh" / f"{STEM}.grid.nc").resolve())
    assert rec["static_nc"] == str((moved / "mesh" / f"{STEM}.static.nc").resolve())
    assert rec["init_nc"] == str((moved / "init" / "init.nc").resolve())
    assert "read from" in capsys.readouterr().out


def test_a_copied_folder_reads_its_copy_not_the_original(tmp_path):
    work = _folder(tmp_path / "node")
    copy = tmp_path / "elsewhere" / "regional_rrfs"
    shutil.copytree(work, copy)
    out = tmp_path / "receipt.json"
    assert _run(["--work-dir", str(copy), "--out", str(out)]) == 0
    rec = json.loads(out.read_text())
    assert rec["grid_nc"].startswith(str(copy.resolve())) and rec["static_nc"].startswith(str(copy.resolve()))


def test_an_unmoved_folder_is_read_as_recorded(tmp_path, capsys):
    work = _folder(tmp_path / "node")
    out = tmp_path / "receipt.json"
    assert _run(["--work-dir", str(work), "--out", str(out)]) == 0
    rec = json.loads(out.read_text())
    assert rec["grid_nc"] == str((work / "mesh" / f"{STEM}.grid.nc").resolve())
    assert "read from" not in capsys.readouterr().out


def test_a_file_kept_outside_the_folder_is_read_at_its_recorded_path(tmp_path):
    shared = tmp_path / "mesh-cache" / f"{STEM}.grid.nc"
    work = _folder(tmp_path / "node", grid_at=shared)
    moved = tmp_path / "box" / "regional_rrfs"
    moved.parent.mkdir(parents=True)
    shutil.move(str(work), str(moved))
    out = tmp_path / "receipt.json"
    assert _run(["--work-dir", str(moved), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["grid_nc"] == str(shared.resolve())


def test_a_file_of_another_size_is_not_taken_for_the_recorded_one(tmp_path, capsys):
    work = _folder(tmp_path / "node")
    moved = tmp_path / "box" / "regional_rrfs"
    moved.parent.mkdir(parents=True)
    shutil.move(str(work), str(moved))
    (moved / "mesh" / f"{STEM}.grid.nc").write_bytes(b"truncated")
    assert _run(["--work-dir", str(moved), "--out", str(tmp_path / "r.json")]) == 4
    assert "missing grid_nc" in capsys.readouterr().err
