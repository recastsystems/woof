"""The station seed file (woof.hex.torch_bridge.training.station_seed) is the file native_column_gradient reads: written
from an ordinary forecast's one-hour history, its start, a column checkpoint and matched reports, it carries every key
the reader takes, in the dtypes it compares, and passes the reader's checks against the recorded case's receipt (start,
lead, initial-state hash, and the terminal fields as bytes). CPU; the native replay itself needs the recording."""
import json
from pathlib import Path

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")
torch = pytest.importorskip("torch")

from woof.hex.torch_bridge import column_tendency  # noqa: E402
from woof.hex.torch_bridge.training import station_seed  # noqa: E402
from woof.hex.torch_bridge.training.station_provenance import file_sha256  # noqa: E402

N, NZ = 400, 12


def mpas_file(path, xtime, *, with_state):
    rng = np.random.default_rng(5)
    lat = np.radians(np.linspace(34.0, 37.0, N))
    lon = np.radians(np.linspace(-99.0, -96.0, N))
    with netCDF4.Dataset(path, "w") as d:
        d.createDimension("Time", None)
        d.createDimension("nCells", N)
        d.createDimension("nVertLevels", NZ)
        d.createDimension("StrLen", 64)
        for name, value in (("latCell", lat), ("lonCell", lon)):
            d.createVariable(name, "f8", ("nCells",))[:] = value
        d.createVariable("ter", "f4", ("nCells",))[:] = rng.uniform(300, 400, N)
        d.createVariable("bdyMaskCell", "i4", ("nCells",))[:] = 0
        d.createVariable("xland", "f4", ("Time", "nCells"))[0] = 1.0
        d.createVariable("xtime", "S1", ("Time", "StrLen"))[0] = netCDF4.stringtoarr(xtime, 64)
        if with_state:
            d.createVariable("t2m", "f4", ("Time", "nCells"))[0] = rng.uniform(280, 290, N)
            d.createVariable("q2", "f4", ("Time", "nCells"))[0] = rng.uniform(0.004, 0.009, N)
            d.createVariable("surface_pressure", "f4", ("Time", "nCells"))[0] = rng.uniform(96000, 98000, N)
    return Path(path)


def observations(path, init):
    with netCDF4.Dataset(init) as d:
        lat, lon, ter = np.degrees(d["latCell"][:]), np.degrees(d["lonCell"][:]), np.asarray(d["ter"][:])
    stations = {f"K{i:03}": {"lat": float(lat[i]), "lon": float(lon[i]), "elev": float(ter[i]) + 20.0}
                for i in range(0, N, 40)}
    rows = [{"stn": sid, "t2m": 284.0 + k * 0.3, "td2m": 276.0 + k * 0.2} for k, sid in enumerate(stations)]
    path.write_text(json.dumps({"stations": stations, "by_lead": {"1": rows}}))
    return path


def test_the_seed_passes_the_readers_checks_against_the_recorded_case(tmp_path):
    init = mpas_file(tmp_path / "init.nc", "2026-12-08_12:00:00", with_state=False)
    history = mpas_file(tmp_path / "history.2026-12-08_13.00.00.nc", "2026-12-08_13:00:00", with_state=True)
    obs = observations(tmp_path / "obs.json", init)
    weights = tmp_path / "initial.npz"
    column_tendency.save_weights(weights, column_tendency.ColumnPhysicsCorrector())
    info = station_seed.write_seed(init=init, history=history, obs=obs, weights=weights, out=tmp_path / "seed.npz")
    assert info["t_count"] == info["td_count"] == N // 40 and info["lead_seconds"] == 3600
    # The recorded case's receipt as native_column_gradient reads it, and its checks, in its own words.
    receipt = {"steps": 20, "init_sha256": file_sha256(init),
               "limited_area_case": {"start_time": "2026-12-08_12:00:00"}}
    with np.load(tmp_path / "seed.npz", allow_pickle=False) as z:
        seed = {k: z[k] for k in z.files}
    n, nz = int(seed["t2m"].size), int(seed["nz"])
    assert n == N and nz == NZ and int(receipt["steps"]) == 20 and nz >= 10
    day = receipt["limited_area_case"]["start_time"][:13].replace("_", "T")
    assert str(seed["date"]) == day and str(seed["init_sha256"]) == receipt["init_sha256"]
    assert int(seed["lead_seconds"]) == 3600
    assert str(seed["start_time"]) == receipt["limited_area_case"]["start_time"][:19].replace("T", "_")
    with netCDF4.Dataset(history) as d:
        for key in ("t2m", "q2", "surface_pressure"):
            physical = np.asarray(d[key][0], np.float32)          # the replay's terminal field, as float32 words
            assert physical.tobytes() == seed["base_" + key].tobytes()
            assert seed[key].shape == (N,) and np.isfinite(seed[key]).all()
    assert np.count_nonzero(seed["t2m"]) == N // 40           # one station per matched cell
    assert str(seed["checkpoint_sha256"]) == file_sha256(weights) and float(seed["loss"]) == info["loss"]
    # The reader adds the seed to its float32 shadow: the gradients cast without loss of range.
    for key in ("t2m", "q2", "surface_pressure"):
        assert np.isfinite(seed[key].astype(np.float32)).all()


def test_a_seed_path_is_never_overwritten(tmp_path):
    (tmp_path / "seed.npz").write_bytes(b"x")
    with pytest.raises(FileExistsError):
        station_seed.write_seed(init=tmp_path / "i", history=tmp_path / "h", obs=tmp_path / "o",
                                weights=tmp_path / "w", out=tmp_path / "seed.npz")


def test_the_door_command_writes_the_seed_file(tmp_path):
    """THE BREAKAGE (0.7.8 to 0.7.12): native_column_gradient --seed named a file that no command of the package wrote,
    so a column fit stopped at a missing file. The command at the bridge's door,
    ``python -m woof.hex.torch_bridge.training.station_seed``, writes it from the files a user has, prints one JSON
    receipt line whose seed hash is the file's, and native_column_gradient's hint names that command."""
    import os
    import subprocess
    import sys
    from woof.hex.torch_bridge.training import native_column_gradient

    init = mpas_file(tmp_path / "init.nc", "2026-12-08_12:00:00", with_state=False)
    history = mpas_file(tmp_path / "history.2026-12-08_13.00.00.nc", "2026-12-08_13:00:00", with_state=True)
    obs = observations(tmp_path / "obs.json", init)
    weights = tmp_path / "initial.npz"
    column_tendency.save_weights(weights, column_tendency.ColumnPhysicsCorrector())
    out = tmp_path / "station-seed.npz"
    src = str(Path(station_seed.__file__).resolve().parents[3])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in (src, os.environ.get("PYTHONPATH")) if p))
    run = subprocess.run([sys.executable, "-m", "woof.hex.torch_bridge.training.station_seed", "--init", str(init),
                          "--history", str(history), "--obs", str(obs), "--weights", str(weights), "--out", str(out)],
                         capture_output=True, text=True, env=env, cwd=tmp_path, timeout=600)
    assert run.returncode == 0, run.stderr
    info = json.loads(run.stdout.strip().splitlines()[-1])
    assert info["seed_sha256"] == file_sha256(out) and info["lead_seconds"] == 3600 and info["t_count"] == N // 40
    with np.load(out, allow_pickle=False) as z:
        assert {"t2m", "q2", "surface_pressure", "base_t2m", "base_q2", "base_surface_pressure", "date",
                "init_sha256", "nz"} <= set(z.files)
    assert "training.station_seed" in native_column_gradient.SEED_HINT
