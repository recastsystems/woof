"""The gfs-sfcf writer's fast-io prefetch: the encoder takes every prefetched field as it is written (no drop and
re-push), so a frame with more fields than the encoder's window closes.  CPU; needs the encoder library."""
import multiprocessing as mp
import os

import numpy as np
import pytest

from woof.hex import gfs_history, history_deflate, history_encode

NCELL, NLEV = 4096, 7


def _frame(path, nfields, queue):
    os.environ["WOOF_HEX_HISTORY_DEFLATE_THREADS"] = "1"          # window 4: fewer than the fields below
    import netCDF4
    history_deflate.prepare()
    layouts = history_deflate._layout({"Time": 1, "nCells": NCELL, "nVertLevels": NLEV},
                                      [("Time", "nCells"), ("Time", "nCells", "nVertLevels")])
    rng = np.random.default_rng(1)
    values = {}
    for i in range(nfields):     # float64 and float32, on cells and on levels: what frame_rows hands the writer
        shape = (NCELL,) if i % 3 else (NLEV, NCELL)
        values[f"f{i:03d}"] = rng.random(shape).astype(np.float64 if i % 2 else np.float32)
    rows = [{"name": name} for name in values]
    with history_deflate.encoder(layouts, "deflate-fast"):
        session = history_encode.active()
        gfs_history.prefetch_rows(session, rows, values, NCELL)
        ds = netCDF4.Dataset(path, "w", format="NETCDF4")
        ds.createDimension("Time", None); ds.createDimension("nCells", NCELL); ds.createDimension("nVertLevels", NLEV)
        for row in rows:                      # as write_frame writes them
            data = np.asarray(values[row["name"]], dtype=np.float32)
            if data.ndim == 1:
                v = ds.createVariable(row["name"], "f4", ("Time", "nCells"), zlib=True, complevel=1)
                if not gfs_history._encoded(v, data[None, :]):
                    v[0, :] = data
            else:
                v = ds.createVariable(row["name"], "f4", ("Time", "nCells", "nVertLevels"), zlib=True, complevel=1)
                if not gfs_history._encoded(v, data.T[None]):
                    v[0, :, :] = data.T
        ds.close()
        queue.put(dict(session.fallbacks))
    with netCDF4.Dataset(path) as d:
        for name, data in values.items():
            got = np.asarray(d[name][0])
            assert np.array_equal(got, data.astype(np.float32) if data.ndim == 1 else data.astype(np.float32).T), name


def test_every_prefetched_field_is_written_from_its_own_job_and_the_frame_closes(tmp_path):
    if not history_deflate.prepare().get("engaged"):
        pytest.skip("the history encoder library is not built here")
    queue = mp.get_context("spawn").Queue()
    proc = mp.get_context("spawn").Process(target=_frame, args=(str(tmp_path / "f.nc"), 24, queue))
    proc.start()
    proc.join(120)
    if proc.is_alive():
        proc.kill()
        pytest.fail("the frame never closed: the encoder deadlocked on re-pushed prefetched fields")
    assert proc.exitcode == 0
    assert queue.get(timeout=5) == {}          # no field dropped, none written HDF5's own way
