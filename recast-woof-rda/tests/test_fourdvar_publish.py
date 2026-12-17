"""The 4dvar command's own status, done marker and manifest, and one-line failures."""
from __future__ import annotations

import datetime as dt
import json
from unittest import mock

import netCDF4 as nc
import numpy as np

from woof_rda import cli
from woof_rda.engines.fast import cycle_driver as fd
from woof_rda.engines.fourdvar import runner


def _obs(where, name, n):
    where.mkdir(parents=True, exist_ok=True)
    with nc.Dataset(str(where / name), "w") as ds:
        ds.createDimension("Location", n)
        ds.createVariable("Location", "i4", ("Location",))[:] = np.arange(n)


def test_counts_read_from_the_window_files(tmp_path):
    t0 = dt.datetime(2025, 3, 15, 18, tzinfo=dt.timezone.utc)
    _obs(tmp_path / "w15_1745_1800Z", "radar_z.nc4", 7)
    _obs(tmp_path / "w15_1745_1800Z", "radar_vr.nc4", 5)
    _obs(tmp_path / "w30_1730_1800Z", "radar_z.nc4", 70)          # another window: not this cycle's
    _obs(tmp_path, "surface_obs_20250315_1800Z.nc4", 3)
    _obs(tmp_path, "surface_obs_20250315_1800Z_holdout.nc4", 99)  # held-out stations: never counted
    _obs(tmp_path, "surface_obs_20250315_18Z.nc4", 3)             # the same reports under the hourly name
    # stations: the number the analysis read, from its receipt (since 1.2.7), not the rows of build-obs's file
    assert cli._fourdvar_obs_counts(tmp_path, t0, {"surface_stations": {"stations_used": 3}}) == {
        "radar_z": 7, "radar_vr": 5, "radar_wind_profile_obs": 0, "asos": 3}
    assert cli._fourdvar_obs_counts(tmp_path, t0, {})["asos"] == 0


def test_publish_writes_manifest_done_and_status_without_internal_words(tmp_path):
    t0 = dt.datetime(2025, 3, 15, 18, tzinfo=dt.timezone.utc)
    fc = tmp_path / "fc_3h"
    fc.mkdir()
    for m in (0, 15, 30):
        (fc / f"history.{t0 + dt.timedelta(minutes=m):%Y-%m-%d_%H.%M.%S}.nc").write_bytes(b"x")
    mesh = tmp_path / "mesh_receipt.json"
    mesh.write_text(json.dumps({"grid_nc": str(tmp_path / "grid.nc")}))
    seen = {}

    def fake_render(fc_dir, grid, cycle_dir, t0_dt, bounds, leads, products, **kw):
        seen.update(leads=list(leads), bounds=bounds, products=[p["field"] for p in products], label=kw["public_label"])
        return {"products": [{"field": "refl10cm_max", "lead_minutes": 0, "path": "forecast/f000/refl10cm_max.png"}],
                "observed_vs_forecast_sheets": []}

    receipt = {"forecast_dir": str(fc), "total_wall_s": 812.5, "degraded": False,
               "stage_wall_times_s": {"free_forecast_s": 300.0}}
    with mock.patch.object(fd, "render_site_products_parallel", side_effect=fake_render):
        cli._fourdvar_publish(tmp_path, mesh, tmp_path, t0, "-94.12,-82.88,32.10,39.50", receipt)
    assert seen == {"leads": [0, 15, 30], "bounds": "-94.12,-82.88,32.10,39.50",
                    "products": ["refl10cm_max", "t2m", "w10m"], "label": "Rapid-Update Forecast"}
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["stage"] == "complete" and status["cycle_complete"] is True and status["cycle_id"] == "c_20250315T1800Z"
    assert json.loads((tmp_path / "done.json").read_text())["status"] == "done"
    manifest = (tmp_path / "public" / "manifest.json").read_text()
    for word in ("4D", "HRRR", "RRFS", "MRMS", "woof_rda_4dvar"):
        assert word not in manifest and word not in (tmp_path / "status.json").read_text()


def test_a_failed_forecast_is_one_line_and_a_failed_status(tmp_path, capsys):
    mesh = tmp_path / "mesh_receipt.json"
    mesh.write_text("{}")
    with mock.patch.object(runner, "run_full_cycle", side_effect=RuntimeError("Forecast x failed rc=2: boom\nmore")):
        rc = cli.main(["run", "--engine", "4dvar", "--background", "hrrr", "--start", "2025-03-15T18:00:00Z",
                       "--mesh-receipt", str(mesh), "--obs-dir", str(tmp_path), "--out-dir", str(tmp_path / "out")])
    assert rc == 1
    err = [ln for ln in capsys.readouterr().err.splitlines() if ln.strip()]
    assert len(err) == 1 and err[0].startswith("ERROR (rc=1): RuntimeError:") and "Traceback" not in err[0]
    status = json.loads((tmp_path / "out" / "status.json").read_text())
    assert status["stage"] == "failed" and "boom" in status["failure_reason"]
