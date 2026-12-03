"""The GFS stream's output off the forecast thread (woof.hex.gfs_history: take_frame, GfsWriter, the encoder):
the rows that leave the card in one copy are the words the host cast gave, and a file written by the writer
process (compressed on every core) is the same bytes as the one the capture thread wrote."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from woof.hex import gfs_history as g

SETTINGS = {"fhzero_hours": 1.0, "fhzero_b_hours": 0.0, "hourly_seconds": 3600.0}


def _step_fields(xp, n, rng):
    f = {k: xp.asarray(rng.normal(280.0, 10.0, n)) for k in ("t2", "tsk", "hfx", "lh", "swdnb", "swupb", "lwdnb")}
    f["q2"] = xp.asarray(rng.uniform(0.0, 0.02, n))
    f["u10"], f["v10"] = xp.asarray(rng.normal(0, 5, n)), xp.asarray(rng.normal(0, 5, n))
    f["wind10m"] = xp.sqrt(f["u10"] ** 2 + f["v10"] ** 2)
    f["rainc"] = xp.asarray(rng.uniform(0, 3, n).astype(np.float32))
    f["rainnc"] = xp.asarray(rng.uniform(0, 3, n).astype(np.float32))
    f["precip_total"] = f["rainc"].astype(xp.float64) + f["rainnc"]
    f["xland"] = xp.asarray(rng.choice([1.0, 2.0], n))
    f["xice"] = xp.asarray(rng.uniform(0, 0.3, n))
    f["ivgtyp"] = xp.asarray(rng.integers(1, 20, n).astype(np.int32))
    return f


def _stream(xp, n, seed=7):
    rng = np.random.default_rng(seed)
    s = g.GfsHistory(xp, n_cells=n, settings=SETTINGS)
    s.seed(_step_fields(xp, n, rng), t_seconds=0.0)
    for i in range(10):
        s.update(_step_fields(xp, n, rng), t_seconds=360.0 * (i + 1), dt_seconds=360.0)
    return s


def test_take_device_block_is_the_host_cast():
    """One (rows, n) float32 block formed on the card holds, row for row, the words the host cast gave."""
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:  # noqa: BLE001
        pytest.skip("no card")
    n = 5000
    s = _stream(cp, n)
    reference = {k: np.ascontiguousarray(cp.asnumpy(v), dtype=np.float32).reshape(-1)[:n]
                 for k, v in s._rows_device(3600.0).items()}
    pending = g.take_frame(s, 3600.0)
    assert isinstance(pending, g.PendingRows)
    got = pending.result()
    assert sorted(got) == sorted(reference)
    for k in reference:
        assert got[k].dtype == np.float32 and got[k].tobytes() == reference[k].tobytes(), k
    # the resets ran after the copy was queued: the hourly bucket starts again
    assert "tmax_max2m" not in s.ext and s.seconds["fhzero"] == 0.0


def test_take_numpy_unchanged():
    s = _stream(np, 50)
    ref = {k: np.ascontiguousarray(np.asarray(v), dtype=np.float32).reshape(-1)[:50] for k, v in s._rows_device(3600.0).items()}
    got, _ = s.take(3600.0)
    assert sorted(got) == sorted(ref)
    for k in ref:
        assert got[k].tobytes() == ref[k].tobytes(), k


def _frame(n, nlev, rng):
    a = {k: rng.uniform(0, 1e-3, (nlev, n)).astype(np.float32) for k in ("qc", "qr", "qi", "qs", "qg", "ni", "nr")}
    a["qv"] = rng.uniform(0, 2e-2, (nlev, n)).astype(np.float32)
    a["theta"] = rng.uniform(280, 400, (nlev, n)).astype(np.float32)
    a["pressure"] = rng.uniform(1e3, 1e5, (nlev, n)).astype(np.float32)
    a["rho"] = rng.uniform(0.1, 1.2, (nlev, n)).astype(np.float32)
    a["w"] = rng.normal(0, 1, (nlev + 1, n)).astype(np.float32)
    a["u_zonal"], a["v_meridional"] = (rng.normal(0, 10, (nlev, n)).astype(np.float32) for _ in range(2))
    a["tslb"], a["smois"] = rng.uniform(250, 300, (4, n)).astype(np.float32), rng.uniform(0, .4, (4, n)).astype(np.float32)
    for k in ("t2", "u10", "v10", "tsk", "pblh", "hfx", "lh", "swdown", "glw", "snow", "snowh", "xice", "q2",
              "surface_pressure"):
        a[k] = rng.uniform(0, 1, n).astype(np.float32)
    a["not_read_by_the_gfs_file"] = np.zeros((nlev, n), np.float32)
    return a


def _geometry(n, nlev, rng):
    z = np.cumsum(rng.uniform(50, 500, (nlev + 1, n)), axis=0)
    return {"lat": rng.uniform(-1.5, 1.5, n), "lon": rng.uniform(0, 6.2, n), "zgrid": z, "ter": z[0]}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_writer_process_writes_the_same_bytes(tmp_path):
    """The writer process (encoder on every core where the library is built) against the capture thread's write:
    the same file, byte for byte, and the same receipt.  Mesh-sized planes, several chunks a variable."""
    n, nlev = 40962, 55
    rng = np.random.default_rng(3)
    arrays, geometry = _frame(n, nlev, rng), _geometry(n, nlev, rng)
    s = _stream(np, n)
    rows = s.take(3600.0)[0]
    label = "2024-05-21_01.00.00"
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    receipts_a, receipts_b = {}, {}
    g.finish_frame(s, receipts_a, tmp_path / "a", label, 10, 360.0, rows, arrays, geometry)
    assert s.error is None
    writer = g.GfsWriter(s, receipts_b, geometry, tmp_path / "b")
    job = g.frame_job(s, tmp_path / "b", label, 10, 360.0, rows, arrays, geometry)
    assert "not_read_by_the_gfs_file" not in job["arrays"]
    writer.submit(job)
    receipt = writer.close()
    assert receipt["mode"] == "writer process", receipt
    assert receipt["frames"][0]["how"] == "writer process"
    a, b = tmp_path / "a" / f"gfs-sfcf.{label}.nc", tmp_path / "b" / f"gfs-sfcf.{label}.nc"
    assert _sha(a) == _sha(b)
    ra = json.loads((tmp_path / "a" / "gfs-history-receipt.json").read_text())
    rb = json.loads((tmp_path / "b" / "gfs-history-receipt.json").read_text())
    for r in (ra, rb):
        r["frames"] = {k: Path(v).name for k, v in r["frames"].items()}
        r["last_frame"]["file"] = Path(r["last_frame"]["file"]).name
    assert ra == rb


def test_encoder_same_bytes_as_hdf5(tmp_path):
    """In this process: write_frame with the history encoder against HDF5's own zlib (skipped where the encoder
    library is not built)."""
    from woof.hex import history_deflate
    if not history_deflate.prepare().get("engaged"):
        pytest.skip("history encoder library not built here")
    n, nlev = 40962, 55
    rng = np.random.default_rng(5)
    arrays, geometry = _frame(n, nlev, rng), _geometry(n, nlev, rng)
    s = _stream(np, n)
    rows = s.take(3600.0)[0]
    table = g.load_table()
    out = {}
    for encode in (False, True):
        timings = {}
        path = tmp_path / f"f{int(encode)}.nc"
        g.write_frame(path, step_rows=rows, arrays=arrays, zgrid=geometry["zgrid"], lat=geometry["lat"],
                      lon=geometry["lon"], ter=geometry["ter"], xtime="2024-05-21_01:00:00", lead_hours=1.0,
                      table=table, found=s.found, settings=s.settings, encode=encode, timings=timings)
        out[encode] = (_sha(path), timings)
    assert out[True][1].get("encoder"), "the encoder did not engage"
    assert out[False][0] == out[True][0]


@pytest.mark.parametrize("workers", [2, 7, 16])
def test_frame_rows_on_column_slices_are_the_same_words(workers):
    """The writer process forms the frame rows on column slices at once: every row, word for word, as one pass."""
    n, nlev = 40962, 55
    rng = np.random.default_rng(11)
    arrays, geometry = _frame(n, nlev, rng), _geometry(n, nlev, rng)
    arrays["o3mr"] = rng.uniform(0, 1e-5, (nlev, n)).astype(np.float32)
    arrays["cldfrac"] = rng.uniform(0, 1, (nlev, n)).astype(np.float32)
    whole = g.frame_rows(arrays, geometry["zgrid"])
    sliced = g.frame_rows_sliced(arrays, geometry["zgrid"], workers)
    assert sorted(whole) == sorted(sliced)
    for k in whole:
        assert whole[k].dtype == sliced[k].dtype and whole[k].shape == sliced[k].shape, k
        assert np.ascontiguousarray(whole[k]).tobytes() == sliced[k].tobytes(), k
