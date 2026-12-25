"""The dated sea temperature and sea ice a gfs_v17 run follows (woof.hex.gfs_v17_sea_records)."""
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import gfs_v17_sea_records as sea

TREF, TSFCO = "reference_sea_surface_temperature", "sea_surface_temperature"
FICE, HICE = "sea_ice_area_fraction_of_sea_area_fraction", "sea_ice_thickness"


def fields(fice, land=None, longitude=None):
    n = len(fice)
    f = {name: np.full(n, 290.0, dtype="f4") for name in
         (TREF, TSFCO, "surface_skin_temperature_over_water", "surface_skin_temperature_after_iteration_over_water")}
    f[TSFCO] += np.float32(1.5)                         # the day's warm layer NSST holds on top
    f[FICE] = np.array(fice, dtype="f4")
    f[HICE] = np.where(f[FICE] > 0, np.float32(1.4), np.float32(0))
    f["surface_skin_temperature_over_ice"] = np.full(n, 250.0, dtype="f4")
    f["temperature_in_ice_layer"] = np.full((2, n), 260.0, dtype="f4")
    f["water_equivalent_accumulated_snow_depth_over_ice"] = np.full(n, 30.0, dtype="f4")
    f["area_type"] = np.where(f[FICE] > 0, 2.0, 0.0).astype("f4")
    f["land_area_fraction"] = np.zeros(n, dtype="f4") if land is None else np.array(land, dtype="f4")
    f["longitude"] = np.zeros(n, dtype="f4") if longitude is None else np.array(longitude, dtype="f4")
    f["min_sea_ice_area_fraction"] = 0.15
    return f


def test_every_longitude_moves_once_a_day_and_before_sunrise():
    longitude = np.radians(np.arange(0.0, 360.0, 1.0))
    seen = np.zeros(360, dtype=int)
    for hour in (0, 6, 12, 18):
        dawn = sea.dawn_cells(longitude, hour, 6.0)
        local = (hour + np.degrees(longitude) / 15.0) % 24
        assert dawn.any() and ((local[dawn] >= 3) & (local[dawn] < 9)).all()
        seen += dawn
    assert (seen == 1).all()
    assert sea.dawn_cells(longitude, 0, 24.0).all()


def test_the_sea_moves_by_the_records_change_and_keeps_its_warm_layer():
    f = fields([0, 0, 0, 0], land=[0, 0, 1, 0])
    done = sea.apply_record(f, sst_change=np.array([.5, .5, .5, -.25], dtype="f4"), sst_open=np.ones(4, bool),
                            ice_now=np.zeros(4, "f4"), ice_before=np.zeros(4, "f4"),
                            dawn=np.array([True, False, True, True]))
    np.testing.assert_allclose(f[TREF], [290.5, 290, 290, 289.75])
    np.testing.assert_allclose(f[TSFCO], [292, 291.5, 291.5, 291.25])
    assert done["sea_cells_moved"] == 2 and done["sea_change_mean_k"] == pytest.approx(.125)


def test_ice_forms_melts_and_changes_with_the_records():
    f = fields([0, .6, .6, 0, .3], land=[0, 0, 0, 1, 0])
    done = sea.apply_record(f, sst_change=None, sst_open=None, dawn=np.ones(5, bool),
                            ice_now=np.array([.4, .05, .7, .9, .3], "f4"), ice_before=np.array([.1, .5, .5, 0, .3], "f4"))
    np.testing.assert_allclose(f[FICE], [.4, 0, .8, 0, .3], rtol=1e-6)
    np.testing.assert_allclose(f[HICE], [.2, 0, 1.4, 0, 1.4], rtol=1e-6)
    np.testing.assert_allclose(f["temperature_in_ice_layer"][:, 0], sea.FREEZING_K)
    np.testing.assert_allclose(f["surface_skin_temperature_over_ice"], [271.2, 250, 250, 250, 250], rtol=1e-6)
    np.testing.assert_allclose(f[TREF][:3], [271.2, 271.2, 290], rtol=1e-6)     # new ice and melted ice sit on freezing water
    np.testing.assert_array_equal(f["area_type"], [2, 0, 2, 0, 2])
    assert f["water_equivalent_accumulated_snow_depth_over_ice"][0] == 0
    assert (done["ice_formed_cells"], done["ice_melted_cells"], done["ice_changed_cells"]) == (1, 1, 1)


def test_a_record_reaches_the_gfs_fields_and_not_only_the_wrf_named_ones(monkeypatch):
    """The defect: records went into sst/xice and the receipt said the updates were on; gfs_v17 read none of it."""
    monkeypatch.setitem(sys.modules, "cupy", np)
    from woof.hex.arwen_surface_update import ArwenSurfaceUpdate
    start = datetime(2025, 1, 19, 0)
    times = [start + timedelta(hours=6 * i) for i in range(6)]
    data = {"sst": np.array([[290 + .1 * i, 288] for i in range(6)], "f4"),
            "xice": np.array([[0, 0]] * 5 + [[0, .5]], "f4")}

    class Reader:
        n_cells, path, record_interval, reads, last_record = 2, b"series", timedelta(hours=6), [], None

        def __init__(self):
            self.times = times

        def read_field(self, path, name, kind, axis, levels, first, cells, record, pointer, size):
            import ctypes
            ctypes.memmove(pointer, data[name.decode()][record].ctypes.data, 4 * cells)
            return 0

    f, told = fields([0, 0]), []
    host = SimpleNamespace(f=f, invalidate_masks=told.append)
    service = ArwenSurfaceUpdate.__new__(ArwenSurfaceUpdate)
    service.backend = SimpleNamespace(_seam=SimpleNamespace(gfs_physics_group=True, _gfs_host=host))
    service.reader, service.order, service.ocean, service.gfs_sea = Reader(), None, None, []
    service.counts = dict(surface=0, green=0)
    service.alarms = SimpleNamespace(surface_rings=lambda now: {"green": False, "surface": True})
    service.reader.__class__.__call__ = lambda self, now, pools: None
    for name in ("pools", "convert_surface", "refresh_classification"):
        setattr(service, name, dict if name == "pools" else (lambda: None))
    for at in times:
        service.records(at)
    # 06 UTC of day two is dawn at longitude 0: the change over 24 hours is 0.4 K
    assert f[TREF][0] == pytest.approx(290.4, abs=1e-3)
    assert f[FICE].tolist() == [0, .5] and told == ["sea_ice_record"]
    assert len(service.gfs_sea) == 5 and service.gfs_sea[-1]["record"] == "2025-01-20T06:00:00"


def planned(**kw):
    base = dict(choice=None, source="gfs", suite="gfs_v17", cycle=datetime(2025, 1, 19, 12), lead_hours=0, hours=120,
                forecast_argv=["forecast"], work=Path("/runs/a"), environ={})
    return sea.plan_sea(**{**base, **kw})


def test_a_plain_run_follows_the_forecasts_records_and_says_so():
    plan = planned()
    assert (plan["mode"], plan["source"], plan["hours"]) == ("forecast", "gfs", 120)
    assert "follow the gfs forecast of 2025-01-19 12Z" in plan["words"]
    assert planned(source="gefs")["source"] == "gfs"                  # a source without records takes GFS's
    assert planned(hours=100)["hours"] == 102                         # the records reach past the last hour
    assert planned(hours=1200)["source"] == "cfs"                     # past GFS's last hour
    late = planned(lead_hours=348, hours=30)
    assert (late["start"], late["cycle"], late["hours"]) == ("2025-02-03T00", "2025-01-19T12", 30)


@pytest.mark.parametrize("words, kw", [
    ("--sea start", dict(choice="start")), ("24 hours or less", dict(hours=24)),
    ("only the gfs_v17 suite", dict(suite="mesoscale_reference")),
    ("strict numerics", dict(forecast_argv=["forecast", "--numerics", "strict"])),
    ("no forecast records reach", dict(hours=9000))])
def test_a_run_that_keeps_the_starts_sea_says_that_too(words, kw):
    plan = planned(**kw)
    assert plan["mode"] == "start" and words in plan["words"] and "for the whole run" in plan["words"]


def test_an_ocean_or_a_supplied_series_is_left_alone():
    assert planned(forecast_argv=["forecast", "--ocean-mode=coupled"])["mode"] == "ocean"
    assert planned(environ={"WOOF_HEX_SURFACE_SERIES": "/x.nc"}) == {
        "mode": "supplied", "path": "/x.nc", "words": "sea temperature and sea ice follow /x.nc"}
    assert planned(choice="forecast", hours=12)["mode"] == "forecast"


def test_the_series_is_built_once_and_a_failed_download_is_said(tmp_path):
    value = {"sea": planned(work=tmp_path), "paths": {"static": str(tmp_path / "static.nc")}}
    calls = []

    def build(argv, log, env):
        calls.append(argv)
        Path(argv[argv.index("--out") + 1]).write_bytes(b"series")
        Path(argv[argv.index("--receipt") + 1]).write_text("{}")
        return 0

    first = sea.stage_sea(value, None, {}, run=build)
    assert first["mode"] == "forecast" and Path(first["path"]).read_bytes() == b"series"
    assert calls[0][calls[0].index("--forecast-cycle") + 1] == "2025-01-19T12"
    assert sea.stage_sea(value, None, {}, run=build)["reused"] and len(calls) == 1
    assert json.loads((tmp_path / "surface_series.receipt.json").read_text())["global_sea"]["hours"] == 120

    def fail(argv, log, env):
        log.write_text("rw_sfc_series: 404 Not Found\n")
        return 1

    other = tmp_path / "other"
    other.mkdir()
    value = {"sea": planned(work=other), "paths": value["paths"]}
    kept = sea.stage_sea(value, None, {}, run=fail)
    assert kept["mode"] == "start" and "404 Not Found" in kept["words"] and "for the whole run" in kept["words"]
    with pytest.raises(ValueError, match="404 Not Found"):
        sea.stage_sea(value, "forecast", {}, run=fail)


def test_a_coast_cell_whose_records_hold_land_does_not_move():
    """GFS 2025-01-19 12Z interpolated to 60 km: open sea off Africa, and a cell off Australia read from land points."""
    open_sea = [302.7, 302.7, 302.8, 303.7, 302.8]
    warm = [300.0, 299.8, 300.2, 303.4, 300.3]
    land = [302.3, 297.0, 317.5, 330.9, 303.6]
    day = [np.array(v, np.float32) for v in zip(open_sea, warm, land)]
    assert sea.is_water(day).tolist() == [True, True, False]


def test_the_start_needs_no_bound_fields_and_a_later_record_does():
    """The series is attached before the first physics call binds the GFS fields; the record there is the start."""
    from types import SimpleNamespace
    start = datetime(2025, 1, 19, 12)
    reader = SimpleNamespace(times=[start + timedelta(hours=6 * n) for n in range(5)], record_interval=timedelta(hours=6))
    service = SimpleNamespace(backend=SimpleNamespace(_seam=SimpleNamespace(_gfs_host=None)), reader=reader, order=None)
    assert sea.advance(service, start) is None
    assert sea.advance(service, start + timedelta(hours=5)) is None
    with pytest.raises(ValueError, match="no bound fields"):
        sea.advance(service, start + timedelta(hours=6))
