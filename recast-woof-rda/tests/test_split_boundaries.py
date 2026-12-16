"""The boundary files corrected by the first stage reach a split run's forecast, as on one card."""
from __future__ import annotations

import inspect

import netCDF4 as nc
import numpy as np
import pytest

pytest.importorskip("cupy")


def test_split_route_writes_and_hands_on_the_corrected_boundaries():
    """1.2.4's split worker never wrote them and named the uncorrected folder in its receipt."""
    from woof_rda.engines.fourdvar import distributed_4dvar as split

    src = inspect.getsource(split._phase_da_worker_main)
    assert "write_corrected_boundaries(" in src
    assert '"lbc_dir": str(fc_lbc_dir)' in src


def test_corrected_boundaries_fade_with_lead_time(tmp_path):
    from woof_rda.engines.fourdvar.analysis_writer import write_corrected_boundaries

    n_cells, n_edges, nz = 5, 7, 3
    src = tmp_path / "lbc"
    src.mkdir()
    for hour in range(3):
        with nc.Dataset(str(src / f"lbc.2025-03-15_1{hour}.00.00.nc"), "w") as ds:
            for name, n in (("Time", 1), ("nCells", n_cells), ("nEdges", n_edges), ("nVertLevels", nz)):
                ds.createDimension(name, n)
            ds.createVariable("lbc_u", "f4", ("Time", "nEdges", "nVertLevels"))[:] = 10.0
            ds.createVariable("lbc_theta", "f4", ("Time", "nCells", "nVertLevels"))[:] = 300.0
            ds.createVariable("lbc_qv", "f4", ("Time", "nCells", "nVertLevels"))[:] = 0.01
    cfg = {"lbc_clip_u_ms": 6.0, "lbc_clip_th_K": 2.5, "lbc_clip_qv_kgkg": 0.002, "lbc_time_decay": [1.0, 0.5, 0.0]}
    out = write_corrected_boundaries(
        src, tmp_path / "out", np.full((nz, n_edges), 9.0), np.full((nz, n_cells), 1.0),
        np.full((nz, n_cells), 0.001), cfg,
    )
    got = []
    for f in sorted(out.glob("lbc.*.nc")):
        with nc.Dataset(str(f)) as ds:
            got.append((float(ds["lbc_u"][0].mean()), float(ds["lbc_theta"][0].mean()), float(ds["lbc_qv"][0].mean())))
    np.testing.assert_allclose(got, [(16.0, 301.0, 0.011), (13.0, 300.5, 0.0105), (10.0, 300.0, 0.01)], rtol=1e-6)
