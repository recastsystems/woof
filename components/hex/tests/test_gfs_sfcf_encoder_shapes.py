"""The gfs-sfcf writer's encoder at the working shapes: 60 km with 127 levels and 30 km with 55 levels.

THE BREAKAGES THESE PREVENT (published 0.7.5, found on a 96 GB card and reproduced here on the CPU):
1. 60 km L127 (163,842 cells): a field the encoder writes straight to the file (``H5Dwrite_chunk``, the chunks HDF5
   would have evicted from its cache) found no HDF5 dataset ("history encoder: HDF5 has no open dataset /ugrd"):
   netCDF-4 creates a variable's dataset when it leaves define mode, and nothing in the frame had written yet. The GFS
   writer process then stopped and every frame after it was written on one thread the plain way (a 60 km L127 run
   waited 41 s at its end for them). Once the dataset existed, a variable on the unlimited ``Time`` dimension still had
   no record in its own dataspace, and the straight chunk write past its extent failed too.
2. 30 km L55 (655,362 cells), fast I/O: the encoder's layouts were read from a probe file with a fixed ``Time`` of 1,
   which chunks the levels of a 655,362-cell field differently ([1, 218454, 19]) from the file's unlimited ``Time``
   ([1, 218454, 14]); every 3-D prefetched field was dropped and pushed again behind the others, and the frame never
   closed (the forecast stopped at its first gfs-sfcf hour).

Each frame is written by :func:`woof.hex.gfs_history.write_frame` itself, encoder engaged, in a fresh process with a
time limit, then read back against the plain path's file. CPU; the encoder library is built by the
library fixture of test_history_deflate.py when it is not built, so this file run alone does not skip.
"""
from __future__ import annotations

import multiprocessing as mp
import os

import numpy as np
import pytest

from woof.hex import gfs_history, history_deflate
from test_history_deflate import library  # noqa: F401 - builds rust/history-deflate when it is not built


def _arrays(ncell: int, nlev: int) -> tuple[dict, np.ndarray]:
    rng = np.random.default_rng(ncell + nlev)
    f = lambda lo, hi, shape: rng.uniform(lo, hi, shape).astype(np.float32)   # noqa: E731
    z = np.cumsum(np.vstack([np.zeros((1, ncell)), f(20.0, 900.0, (nlev, ncell))]), axis=0)
    arrays = {"u_zonal": f(-40, 40, (nlev, ncell)), "v_meridional": f(-40, 40, (nlev, ncell)),
              "qv": f(0, 0.02, (nlev, ncell)), "qc": f(0, 1e-3, (nlev, ncell)), "theta": f(250, 400, (nlev, ncell)),
              "pressure": f(1e3, 1.05e5, (nlev, ncell)), "w": f(-2, 2, (nlev + 1, ncell)),
              "rho": f(0.01, 1.3, (nlev, ncell)), "u10": f(-20, 20, (ncell,)), "v10": f(-20, 20, (ncell,)),
              "surface_pressure": f(5e4, 1.05e5, (ncell,))}
    return arrays, z


def _write(path: str, ncell: int, nlev: int, encode: bool, fast: bool, queue) -> None:
    if fast:
        os.environ["GPUWM_FWD_SPEED"] = "1"
        os.environ["WOOF_HEX_NUMERICS"] = "fast"     # the forecast's numerics, which fast mode needs
    else:
        os.environ.pop("GPUWM_FWD_SPEED", None)
    os.environ.setdefault("WOOF_HEX_HISTORY_DEFLATE_THREADS", "4")
    arrays, z = _arrays(ncell, nlev)
    lat = np.linspace(-1.5, 1.5, ncell)
    lon = np.linspace(0.0, 6.2, ncell)
    table = gfs_history.load_table()
    try:
        timings: dict = {}
        if encode:
            history_deflate.prepare()
        gfs_history.write_frame(__import__("pathlib").Path(path), step_rows={}, arrays=arrays, zgrid=z, lat=lat,
                                lon=lon, ter=z[0], xtime="2024-05-21_03:00:00", lead_hours=3.0, table=table,
                                found={}, settings=gfs_history.settings_from_env(table), encode=encode,
                                timings=timings)
        enc = timings.get("encoder") or {}
        stats = enc.get("encode_stats") or {}
        queue.put({"ok": True, "engaged": bool(timings.get("encoder")),
                   "fallbacks": dict(stats.get("fallbacks") or {})})
    except Exception as error:  # noqa: BLE001 - reported to the test
        queue.put({"ok": False, "error": f"{type(error).__name__}: {error}"})


def _run(path: str, ncell: int, nlev: int, encode: bool, fast: bool, limit_s: float) -> dict:
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_write, args=(path, ncell, nlev, encode, fast, queue))
    proc.start()
    proc.join(limit_s)
    if proc.is_alive():
        proc.kill()
        proc.join()
        return {"ok": False, "error": f"the frame did not close in {limit_s:g} s (the writer is stuck)"}
    return queue.get(timeout=10) if not queue.empty() else {"ok": False, "error": f"exit code {proc.exitcode}"}


def _same_values(a: str, b: str) -> None:
    import netCDF4
    with netCDF4.Dataset(a) as x, netCDF4.Dataset(b) as y:
        assert set(x.variables) == set(y.variables)
        for name in x.variables:
            if name == "xtime":
                continue
            p, q = np.asarray(x[name][:]), np.asarray(y[name][:])
            assert p.shape == q.shape and np.array_equal(p.view(np.uint8), q.view(np.uint8)), name
            assert x[name].ncattrs() == y[name].ncattrs(), name


@pytest.mark.parametrize("ncell,nlev,fast", [
    (163_842, 127, False),       # 60 km L127, default numerics: the straight chunk writes (breakage 1)
    (163_842, 127, True),        # the same with GPUWM_FWD_SPEED=1 (fast I/O)
    (655_362, 55, True),         # 30 km L55 with fast I/O: the layout of the unlimited Time (breakage 2)
])
def test_the_encoded_gfs_frame_closes_and_holds_the_plain_frames_values(tmp_path, ncell, nlev, fast, library):
    plain = _run(str(tmp_path / "plain.nc"), ncell, nlev, False, fast, 900.0)
    assert plain["ok"], plain
    got = _run(str(tmp_path / "encoded.nc"), ncell, nlev, True, fast, 300.0)
    assert got["ok"], got
    assert got["engaged"], got
    assert got["fallbacks"] == {}, got
    _same_values(str(tmp_path / "plain.nc"), str(tmp_path / "encoded.nc"))
