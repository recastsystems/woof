"""The mesh receipt waits for every boundary hour WOOF-HEX-A's lbc-series.json announces (a boundary producer can
still be writing when `woof hex regional --stage lbc` returns), and refuses rc 4 naming the hours still missing."""
from __future__ import annotations

import json
import sys
import threading
import time

import netCDF4 as nc
import numpy as np

from woof_rda.obs import mesh_receipt

TIMES = ["2025-03-15_17:00:00", "2025-03-15_18:00:00", "2025-03-15_19:00:00", "2025-03-15_20:00:00"]


def _work(tmp_path, ready: int):
    mesh = tmp_path / "work" / "mesh"
    mesh.mkdir(parents=True)
    (mesh / "mesh-rows.json").write_text(json.dumps({"rows": [{"name": "q3.test", "kind": "generated-cull"}]}))
    (mesh / "q-cull.grid.nc").write_bytes(b"x")
    (mesh / "q-cull.static.nc").write_bytes(b"x")
    (mesh / "q-cull.lbc").mkdir()
    init = tmp_path / "work" / "init"
    init.mkdir()
    with nc.Dataset(str(init / "init.nc"), "w") as ds:
        for d, n in (("nCells", 3), ("nEdges", 4), ("nVertLevels", 2), ("Time", 1), ("StrLen", 64)):
            ds.createDimension(d, n)
        ds.createVariable("xtime", "S1", ("Time", "StrLen"))[0, :] = np.array(list(TIMES[0].ljust(64)), dtype="S1")
    lbc = mesh / "q-cull.lbc"
    (lbc / "lbc-series.json").write_text(json.dumps({"valid_times": TIMES}))

    def put(t):
        name = f"lbc.{t.replace(':', '.')}.nc"
        (lbc / name).write_bytes(b"x")
        (lbc / (name + ".ready.json")).write_text("{}")

    for t in TIMES[:ready]:
        put(t)
    return tmp_path / "work", put


def _run(argv):
    old = sys.argv
    try:
        sys.argv = ["woof-rda mesh-receipt", *argv]
        return mesh_receipt.main()
    finally:
        sys.argv = old


def test_waits_for_the_hours_still_being_written(tmp_path):
    work, put = _work(tmp_path, ready=2)
    late = threading.Thread(target=lambda: (time.sleep(1.0), [put(t) for t in TIMES[2:]]))
    late.start()
    out = tmp_path / "receipt.json"
    rc = _run(["--work-dir", str(work), "--out", str(out), "--wait-s", "30"])
    late.join()
    assert rc == 0
    assert len(json.loads(out.read_text())["lbc_files"]) == 4


def test_refuses_naming_the_missing_hours(tmp_path, capsys):
    work, _ = _work(tmp_path, ready=2)
    rc = _run(["--work-dir", str(work), "--out", str(tmp_path / "r.json"), "--wait-s", "0"])
    assert rc == 4
    err = capsys.readouterr().err
    assert "2 of 4" in err and "lbc.2025-03-15_19.00.00.nc" in err
