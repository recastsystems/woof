"""The 4dvar analysis reads the stations `woof rda build-obs` wrote, and status.json counts only stations it read.

Before 1.2.7 the analysis read stations only from surface_dense_*.npz in --aux-obs-dir (no public command writes
one), so a public cycle analysed radar alone while its status counted build-obs's stations as used. CPU only.
"""
import datetime as dt
from pathlib import Path

import numpy as np
import pytest

from woof_rda.obs.radar_3d_obs_builder import write_obs_group_nc4

T0 = dt.datetime(2026, 12, 10, 4, 30, tzinfo=dt.timezone.utc)


def _station_file(path: Path, n: int = 3) -> Path:
    ep = np.full(n, int(T0.timestamp()) - 300, dtype=np.int64)
    write_obs_group_nc4(
        path,
        {
            "latitude": (np.linspace(33.0, 34.0, n).astype(np.float32), "degrees_north"),
            "longitude": (np.linspace(-84.0, -83.0, n).astype(np.float32), "degrees_east"),
            "dateTime": (ep, "seconds since 1970-01-01T00:00:00Z"),
            "stationIdentification": (np.array([f"K{i:03d}" for i in range(n)], dtype=object), ""),
        },
        {
            "airTemperature": (np.linspace(280.0, 282.0, n).astype(np.float32), np.ones(n, np.float32), "K"),
            "specificHumidity": (np.full(n, 0.006, np.float32), np.ones(n, np.float32), "kg kg-1"),
            "windEastward": (np.full(n, 2.0, np.float32), np.ones(n, np.float32), "m s-1"),
            "windNorthward": (np.full(n, -1.0, np.float32), np.ones(n, np.float32), "m s-1"),
        },
    )
    return path


def test_analysis_reads_the_build_obs_station_file(tmp_path):
    from woof_rda.engines.fourdvar import runner

    _station_file(tmp_path / "surface_obs_20261210_0430Z.nc4")
    pts, src = runner._buildobs_surface_points([tmp_path], T0)
    assert src == tmp_path / "surface_obs_20261210_0430Z.nc4"
    assert set(pts) >= set(runner.SURFACE_DENSE_KEYS)
    assert len(pts["lat"]) == 3 and np.all(pts["split_withheld"] == 0)
    np.testing.assert_allclose(pts["T2m_k"], [280.0, 281.0, 282.0], rtol=0, atol=1e-4)
    np.testing.assert_allclose(pts["epoch"], T0.timestamp() - 300)
    assert list(pts["station"]) == ["K000", "K001", "K002"]


def test_the_held_out_stations_are_never_read(tmp_path):
    from woof_rda.engines.fourdvar import runner

    _station_file(tmp_path / "surface_obs_20261210_0430Z_holdout.nc4")
    assert runner._buildobs_surface_points([tmp_path], T0) == (None, None)


def test_the_window_folder_finds_the_file_beside_it(tmp_path):
    from woof_rda.engines.fourdvar import runner

    _station_file(tmp_path / "surface_obs_20261210_04Z.nc4")
    win = tmp_path / "w15_0415_0430Z"
    win.mkdir()
    pts, src = runner._buildobs_surface_points([win, win.parent], T0)
    assert src == tmp_path / "surface_obs_20261210_04Z.nc4" and len(pts["lat"]) == 3


@pytest.mark.parametrize("used", [0, 7])
def test_status_counts_only_the_stations_the_analysis_read(tmp_path, used):
    from woof_rda import cli

    _station_file(tmp_path / "surface_obs_20261210_0430Z.nc4", n=5)
    counts = cli._fourdvar_obs_counts(tmp_path, T0, {"surface_stations": {"stations_used": used}})
    assert counts["asos"] == used
    assert cli._fourdvar_obs_counts(tmp_path, T0, None)["asos"] == 0


def test_the_radar_window_folder_build_obs_wrote_is_found(tmp_path):
    from woof_rda.engines.fourdvar import runner

    win = tmp_path / "w15_0415_0430Z"
    win.mkdir()
    assert runner.resolve_radar_window_dir(tmp_path, T0, 15) == tmp_path      # no radar anywhere: the folder given
    (win / "radar_z.nc4").write_bytes(b"")
    assert runner.resolve_radar_window_dir(tmp_path, T0, 15) == win           # build-obs's window folder
    assert runner.resolve_radar_window_dir(win, T0, 15) == win                # the window folder itself


def test_station_humidity_reaches_the_analysis_as_the_models_mixing_ratio(tmp_path):
    """The file holds vapour per kg of moist air, the model per kg of dry air. Compared as they were, a station at a
    dew point of 24 C read 0.36 g/kg (0.3 K of dew point) too dry."""
    from woof_rda.engines.fourdvar import runner
    from woof_rda.obs.build_cycle_obs import station_row

    td, alti = 297.15, 29.92
    row = station_row("K000", 33.0, -84.0, 0.0, T0.timestamp() - 300, 303.0, td, 180.0, 5.0, alti)
    p = alti * 3386.389
    e = 611.2 * np.exp(17.67 * (td - 273.15) / (td - 29.65))
    write_obs_group_nc4(
        tmp_path / "surface_obs_20261210_0430Z.nc4",
        {"latitude": (np.array([33.0], "f4"), ""), "longitude": (np.array([-84.0], "f4"), ""),
         "dateTime": (np.array([int(row["t"])]), "seconds since 1970-01-01T00:00:00Z"),
         "stationIdentification": (np.array(["K000"], dtype=object), "")},
        {"specificHumidity": (np.array([row["q"]], "f4"), np.ones(1, "f4"), "kg kg-1")},
    )
    pts, _ = runner._buildobs_surface_points([tmp_path], T0)
    np.testing.assert_allclose(pts["qv2m"], 0.622 * e / (p - e), rtol=1e-5)
    assert 0.622 * e / (p - e) - row["q"] > 3.4e-4


def test_a_high_station_with_no_altimeter_setting_is_not_taken_to_be_at_1000_hpa():
    from woof_rda.obs.build_cycle_obs import station_row

    td, elev = 283.15, 1600.0
    e = 611.2 * np.exp(17.67 * (td - 273.15) / (td - 29.65))
    q = station_row("KDEN", 39.8, -104.7, elev, 0.0, 300.0, td, 180.0, 5.0, float("nan"))["q"]
    # 835 hPa in the standard atmosphere; 1000 hPa gave 7.6 g/kg where the air holds 9.2
    assert abs(q - 0.622 * e / (83500.0 - 0.378 * e)) < 2e-5
