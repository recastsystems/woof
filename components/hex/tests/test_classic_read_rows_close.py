"""read_rows closes its mmap with no array still exporting it, on thread workers (woof.hex.classic_netcdf).

THE BREAKAGE (18 Dec 2026, published woof hex 0.7.11 on CPython 3.14t): the two-rank 1 km Kentucky nest stopped at its
first boundary read, ``read_rows`` -> ``mapping.close()`` -> "BufferError: cannot close exported pointers exist",
because the thread tasks' argument tuples still held the mmap-backed words when the map was closed.  This reads rows
of a classic file on several workers many times over; before the fix it raises that BufferError on a free-threaded
build (and now and then on a GIL build), after it every read returns the rows the file holds.
"""

from __future__ import annotations

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")

from woof.hex.classic_netcdf import extents, read_rows  # noqa: E402


@pytest.fixture()
def classic(tmp_path):
    path = tmp_path / "lbc-like.nc"
    rng = np.random.default_rng(7)
    data = rng.standard_normal((300_000, 8)).astype(np.float32)   # 300 k rows: five thread tasks of 2^16 rows
    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as ds:
        ds.createDimension("nCells", data.shape[0])
        ds.createDimension("nVertLevels", data.shape[1])
        ds.createVariable("lbc_theta", "f4", ("nCells", "nVertLevels"))[:] = data
        ds.createVariable("lbc_qv", "f4", ("nCells", "nVertLevels"))[:] = data * 2
    return path, data


def test_read_rows_closes_its_map_on_thread_workers(classic):
    path, data = classic
    table, _numrecs = extents(path)
    rows = np.arange(0, data.shape[0], 1, dtype=np.int64)[::-1].copy()     # every row, a rank's permuted order
    for _ in range(40):
        got = read_rows(path, ["lbc_theta", "lbc_qv"], table, {"lbc_theta": rows, "lbc_qv": rows[::2].copy()},
                        workers=8)
        np.testing.assert_array_equal(got["lbc_theta"], data[rows])
        np.testing.assert_array_equal(got["lbc_qv"], data[rows[::2]] * 2)
