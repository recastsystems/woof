"""Hour 0's 2 m temperature is the start's own at the model's ground; its dew point is never above it; the log says both.

Breakage: over calm snow (New York, 3 Feb 2026 00Z, convection_permitting) the first physics call that hour 0 was taken
from stood 3.3 C from 89 stations, the start 1.7 C. The raw start value is no answer either: a 3 km mountain read the
valley's warmth (Mount Kinabalu 76 F at f000, 49 F an hour later), so the temperature moves with the ground.
"""
from __future__ import annotations

import json
from collections import deque

import numpy as np
import pytest

from woof.hex import f000_first_call as first
from woof.hex import start_settings, start_two_metre as two

KAPPA = 287.04 / 1004.5
P = np.array([95000.0, 70000.0, 100000.0])
T1 = np.array([266.0, 280.0, 298.0])                   # snow plain, mountain, warm sea
START = np.array([264.0, 296.0, 299.0], np.float32)    # what the source's ground has
CALL = np.array([258.0, 281.0, 298.5], np.float32)
QCALL = np.array([0.0014, 0.0180, 0.0190], np.float32)  # the mountain's is above saturation there
THETA = (T1 / (P / 1e5) ** KAPPA).astype(np.float32)


def _record(init, moved=(0.0, -10.4, 0.0), t2=START, theta=THETA):
    np.savez(two.beside(init), t2=np.asarray(t2, np.float32), moved=np.asarray(moved, np.float32), theta=np.asarray(theta))


def _frame(init, **changed):
    arrays = {"t2m": CALL.copy(), "q2": QCALL.copy(), "th2m": (CALL * (1e5 / P) ** KAPPA).astype(np.float32)}
    given = {"frame_t2": START, "theta": np.stack([THETA, THETA + 2], axis=1)[None], "surface_pressure": P, **changed}
    return arrays, first.two_metre_of_the_start(arrays, init, given.pop("frame_t2"), temperature="t2m", humidity="q2",
                                                potential="th2m", **given)


def test_the_starts_own_temperature_is_moved_to_the_models_ground(tmp_path):
    _record(tmp_path / "init.nc")
    arrays, record = _frame(tmp_path / "init.nc")
    assert record["applied"] and arrays["t2m"].dtype == np.float32
    assert arrays["t2m"] == pytest.approx([264.0, 285.6, 299.0], abs=1e-3)
    assert arrays["th2m"] == pytest.approx(arrays["t2m"] * (1e5 / P) ** KAPPA, rel=1e-6)


def test_the_dew_point_is_the_first_calls_and_never_above_the_temperature(tmp_path):
    _record(tmp_path / "init.nc")
    arrays, record = _frame(tmp_path / "init.nc")
    assert record["dew_point_held_to_the_temperature_cells"] == 1
    assert arrays["q2"][0] == QCALL[0] and arrays["q2"][2] == QCALL[2]
    vapour = arrays["q2"].astype(float) * P / (0.622 + arrays["q2"].astype(float))
    log = np.log(vapour / 611.2)
    dew = 243.5 * log / (17.67 - log) + 273.15
    assert (dew <= arrays["t2m"]).all() and dew[1] == pytest.approx(285.6, abs=0.1)
    assert "held to the temperature in 1 of 3 cells" in first.hour_0_line(record, 3)


def test_without_a_start_temperature_the_first_call_stays_and_the_record_says_why(tmp_path):
    arrays, record = _frame(tmp_path / "init.nc")
    assert not record["applied"] and "no 2 m record" in record["temperature"]
    assert np.array_equal(arrays["t2m"], CALL)
    assert arrays["q2"][1] < QCALL[1]                                # still no dew point above the temperature
    assert _frame(None)[1]["temperature"].startswith("the forecast's first physics call")


def test_a_start_changed_after_it_was_made_has_no_temperature_of_its_own(tmp_path):
    _record(tmp_path / "init.nc")
    warmed = np.stack([THETA + np.array([0, 0, 0.5], np.float32), THETA], axis=1)[None]
    for changed in ({"theta": warmed}, {"frame_t2": START + np.float32(0.1)}):
        arrays, record = _frame(tmp_path / "init.nc", **changed)
        assert not record["applied"] and "changed after it was made" in record["reason"]
        assert np.array_equal(arrays["t2m"], CALL)
    two.beside(tmp_path / "init.nc").write_bytes(b"not a record")
    assert "cannot be read" in _frame(tmp_path / "init.nc")[1]["reason"]


def test_cells_outside_the_source_take_the_first_calls(tmp_path):
    _record(tmp_path / "init.nc", moved=(0.0, np.nan, 0.0))
    arrays, record = _frame(tmp_path / "init.nc")
    assert record["cells_without"] == 1 and arrays["t2m"][1] == CALL[1] and arrays["t2m"][0] == START[0]


def _start(path, t2=START):
    from netCDF4 import Dataset
    with Dataset(path, "w") as data:
        data.createDimension("Time", 1), data.createDimension("nCells", 3), data.createDimension("nVertLevels", 2)
        for name, values in (("latCell", np.radians([10.0, 10.5, 11.0])), ("lonCell", np.radians([20.0, 20.5, 21.0])),
                             ("ter", [100.0, 2600.0, 0.0])):
            data.createVariable(name, "f8", ("nCells",))[:] = values
        data.createVariable("landmask", "i4", ("nCells",))[:] = [1, 1, 0]
        data.createVariable("t2m", "f4", ("Time", "nCells"))[0] = t2
        data.createVariable("theta", "f4", ("Time", "nCells", "nVertLevels"))[0] = np.stack([THETA, THETA + 2], axis=1)
    return path


@pytest.fixture
def ground(monkeypatch):
    heights = {"outside": np.array([100.0, 1000.0, 80.0]), "inside": np.array([100.0, 2000.0, np.nan])}
    monkeypatch.setattr(two, "_ground", lambda met, latitude, longitude:
                        (heights[met.name], None) if met.name in heights else (None, "the source has no 2 m temperature"))


def test_the_init_door_keeps_the_temperature_and_how_far_the_ground_moves_it(tmp_path, ground):
    pytest.importorskip("netCDF4")
    init = _start(tmp_path / "init.nc")
    receipt = two.keep(init, "outside")
    assert receipt["kept"] and receipt["cells_moved_over_50_m"] == 1 and receipt["largest_move_c"] == pytest.approx(10.4)
    value, why = two.own(init, START, THETA)
    assert why is None and value == pytest.approx([264.0, 285.6, 299.0], abs=1e-3)    # open sea has no ground


def test_a_blend_takes_both_grounds_by_weight(tmp_path, ground):
    pytest.importorskip("netCDF4")
    init = _start(tmp_path / "init.nc")
    assert two.keep(init, "outside", inside=("inside", np.array([1.0, 0.25, 0.0])))["kept"]
    moved = two.read(init)[0]["moved"]
    assert moved == pytest.approx([0.0, 0.0065 * (1250 - 2600), 0.0], abs=1e-4)


def test_a_source_without_a_two_metre_temperature_keeps_none(tmp_path, ground):
    pytest.importorskip("netCDF4")
    for t2, met in ((np.zeros(3, np.float32), "outside"), (START, "none")):
        init = _start(tmp_path / "init.nc", t2)
        _record(init)
        receipt = two.keep(init, met)
        assert not receipt["kept"] and receipt["reason"] == "the source has no 2 m temperature"
        assert not two.beside(init).exists()


def test_whatever_stops_the_record_leaves_the_start_and_is_named(tmp_path):
    init = tmp_path / "init.nc"
    init.write_bytes(b"a start the record cannot read")
    receipt = two.keep(init, tmp_path / "met")
    assert not receipt["kept"] and receipt["reason"].startswith("it could not be kept") and init.is_file()


def test_a_start_converted_for_another_suite_keeps_the_record(tmp_path):
    _record(tmp_path / "init.nc")
    two.carry(tmp_path / "init.nc", tmp_path / "init.suite.nc")
    assert two.read(tmp_path / "init.suite.nc")[0]["t2"] == pytest.approx(START)
    two.carry(tmp_path / "other.nc", tmp_path / "init.suite.nc")
    assert two.read(tmp_path / "init.suite.nc")[0] is None


def test_the_mpas_writers_frame_and_file_say_where_the_temperature_is_from(tmp_path, capsys):
    from woof.hex.mpasphys.streams_output_v842 import PhysicsStreams
    from woof.hex.output import HistoryField
    _record(tmp_path / "init.nc")
    cells, levels = ("nCells",), ("nCells", "nVertLevels")
    snapshot = {"t2m": HistoryField(START.copy(), cells, {"units": "K"}), "q2": HistoryField(QCALL.copy(), cells, {}),
                "th2m": HistoryField(np.zeros(3, np.float32), cells, {}), "u10": HistoryField(np.ones(3, np.float32), cells, {}),
                "theta": HistoryField(np.stack([THETA, THETA + 2], axis=1), levels, {}),
                "pressure": HistoryField(np.stack([P, P - 1000], axis=1).astype(np.float32), levels, {}),
                "surface_pressure": HistoryField(P.astype(np.float32), cells, {})}
    call = {"t2m": CALL, "q2": QCALL, "th2m": np.full(3, 300.0, np.float32), "u10": np.full(3, 9.0, np.float32)}
    writer = PhysicsStreams.__new__(PhysicsStreams)
    writer._held_first, writer._first_frame_from_first_call = ([], snapshot, None, 0, {}, None, 0), True
    writer._f000_reflectivity, writer._inflight, writer.start_init = None, deque(), tmp_path / "init.nc"
    writer._read_first_call = lambda names: {name: call[name] for name in names if name in call}
    writer._submit_encode, writer._encode = (lambda *args, **kwargs: None), None
    record = writer.complete_first_frame()
    assert np.asarray(snapshot["t2m"].values) == pytest.approx([264.0, 285.6, 299.0], abs=1e-3)
    assert snapshot["t2m"].attrs["units"] == "K" and snapshot["t2m"].attrs["hour_0"].startswith("the start's own")
    assert snapshot["q2"].attrs["hour_0"].startswith("the forecast's first physics call")
    assert np.asarray(snapshot["th2m"].values)[0] == pytest.approx(264.0 * (1e5 / P[0]) ** KAPPA, rel=1e-5)
    assert np.array_equal(np.asarray(snapshot["u10"].values), np.ones(3))          # the start's own wind, as before
    assert record["two_metre_of_the_start"]["applied"]
    assert "HOUR 0 2 m temperature: the start's own" in capsys.readouterr().out


def test_the_arwen_drivers_frame_takes_the_starts_temperature(tmp_path):
    pytest.importorskip("netCDF4")
    from woof.hex.drivers import run_cuda_v841_forecast as forecast
    _record(tmp_path / "init.nc")
    arrays = {"t2": START.copy(), "q2": QCALL.copy(), "u10": np.ones(3, np.float32), "v10": np.ones(3, np.float32),
              "theta": np.stack([THETA, THETA + 2]), "pressure": np.stack([P, P - 1000]).astype(np.float32),
              "surface_pressure": P.astype(np.float32)}
    snapshot = {"arrays": arrays, "receipt": {"step": 0, "arrays": {name: {} for name in arrays},
                                              "f000_completed_surface_diagnostics": {"q2": {"source": "start file q2"}}}}
    record = forecast.complete_f000_from_first_call(snapshot, {"t2": CALL, "q2": QCALL}, tmp_path / "init.nc")
    assert np.asarray(arrays["t2"]) == pytest.approx([264.0, 285.6, 299.0], abs=1e-3)
    assert record["two_metre_of_the_start"]["dew_point_held_to_the_temperature_cells"] == 1


def test_the_log_names_the_starts_settings_and_who_chose_them(tmp_path, capsys):
    init = tmp_path / "init.nc"
    assert "not known" in start_settings.settings(init)[0]
    (tmp_path / "init.nc.provenance.json").write_text(json.dumps({
        "source_soil": {"source_soil_model": "htessel", "moisture": "moved to RUC's soils, then to its levels",
                        "ruc_soil_step": "corrected", "chosen_by": "the producer row"},
        "snow_depth": {"choice": "source", "chosen_by": "default", "mean_density_kg_m3": 256.0},
        "column_cloud": {"applied": False, "reason": "WOOF_HEX_SOURCE_CLOUD is off"},
        "start_two_metre": {"kept": True}}))
    start_settings.print_settings(init)
    text = capsys.readouterr().out
    for words in ("RUC soil step corrected (chosen by the producer row)", "snow depth source (chosen by default): mean density "
                  "256 kg/m3", "cloud not in the start: WOOF_HEX_SOURCE_CLOUD is off", "2 m temperature for hour 0 kept"):
        assert words in text
    assert all(line.startswith("START SETTING ") for line in text.splitlines())


def test_a_source_that_carries_its_cloud_level_by_level_is_not_said_to_have_none(tmp_path):
    init = tmp_path / "init.nc"
    (tmp_path / "init.nc.provenance.json").write_text(json.dumps({
        "column_cloud": {"applied": False, "reason": "the first guess has no column cloud amount with a cloud cover"},
        "first_guess_hydrometeors": {"applied": True, "chosen_by": "default", "first_guess_records": ["QC", "QI"]}}))
    assert start_settings.settings(init) == [
        "the source's cloud and precipitation in the start, level by level (chosen by default): QC, QI"]


def test_a_forecast_says_which_land_sets_its_mesh_was_made_from(tmp_path, monkeypatch, capsys):
    """A mesh made here has deep soil about 2 C warmer than NCAR's file and another soil map, and no line said so."""
    import json
    receipt = tmp_path / "static-receipt.json"
    receipt.write_text(json.dumps({"datasets": [{"field": "soilcat_top", "path": "/g/texture_top"},
                                                {"field": "soiltemp", "path": "/g/soiltemp_era5_1deg"}]}))
    rows = tmp_path / "mesh-rows.json"
    rows.write_text(json.dumps({"rows": [{"name": "hex-mine", "static_receipt": str(receipt)}]}))
    monkeypatch.setenv("WOOF_HEX_MESH_ROWS", str(rows))
    start_settings.print_settings(tmp_path / "init.nc", "hex-mine")
    said = capsys.readouterr().out
    assert "START SETTING soil types from SoilGrids" in said
    assert "START SETTING deep soil temperature from ERA5's 1990-2019 mean (about 2 C warmer" in said
    assert start_settings.land_settings(None) == [] and start_settings.land_settings(tmp_path / "none.json") == []


def _region(path, cells, latitude=(0.1, 0.2, 0.3), longitude=(1.0, 1.0, 1.0)):
    from netCDF4 import Dataset
    with Dataset(path, "w") as data:
        data.createDimension("nCells", len(cells))
        for name, values in (("latCell", latitude), ("lonCell", longitude)):
            data.createVariable(name, "f8", ("nCells",))[:] = np.asarray(values)[list(cells)]


def test_a_region_cut_out_of_a_start_takes_its_cells_of_the_record(tmp_path, monkeypatch):
    """A region of `woof hex country` is cut out of a larger start. The record stayed with the larger one, so hour 0 of every
    region had the first physics call's 2 m temperature and its log said the start was made before the record existed."""
    from woof.hex import cull_door
    whole, part = tmp_path / "whole.nc", tmp_path / "part.nc"
    _region(whole, (0, 1, 2))
    _record(whole)

    def engine(argv, **_):
        _region(part, (2, 0))
        return type("Done", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(cull_door.subprocess, "run", engine)
    row = cull_door.cull_one(tmp_path / "rw_mpas_mesh", whole, tmp_path / "region.json", part)
    assert row["start_two_metre"]["kept"] and row["start_two_metre"]["cells"] == 2
    value, why = two.own(part, START[[2, 0]], THETA[[2, 0]])
    assert why is None and value == pytest.approx([299.0, 264.0])
    two.beside(whole).unlink()                                       # a grid or a static has none, and an old one goes
    assert "start_two_metre" not in cull_door.cull_one(tmp_path / "rw_mpas_mesh", whole, tmp_path / "region.json", part)
    assert not two.beside(part).exists()


def test_a_region_of_another_mesh_takes_no_record(tmp_path):
    _region(tmp_path / "whole.nc", (0, 1, 2))
    _record(tmp_path / "whole.nc")
    _region(tmp_path / "part.nc", (0, 1), latitude=(0.1, 0.25, 0.3))
    receipt = two.cut(tmp_path / "whole.nc", tmp_path / "part.nc")
    assert not receipt["kept"] and "are not cells of the start" in receipt["reason"]
    assert not two.beside(tmp_path / "part.nc").exists()


@pytest.mark.parametrize("kept", [True, False])
def test_a_blend_over_a_regions_start_makes_its_own_record_from_the_outside_starts(tmp_path, ground, kept):
    """The blend gets the outside start under another name and has no first guess of it: a region is cut out of a larger start,
    and its provenance stays behind. The door left the record behind too, so the blend kept none and hour 0 had none."""
    from woof.hex.blend_start import _two_metre
    from woof.hex.regional_door import blend_over_start
    init, out = _start(tmp_path / "mesh.init.nc"), tmp_path / "blend"
    _record(init) if kept else None                                 # 1,600 m from the outside source's ground: -10.4 K
    out.mkdir()
    blended = START + np.float32(1.5)

    def run(argv):
        made = _start(out / "init.nc", blended)
        _two_metre(made, None, argv[argv.index("--outside-init") + 1], "inside", np.array([1.0, 0.25, 0.0]))
        return 0

    blend_over_start("hrrr-gfs", "gfs", cycle="2026-12-20T00", lead=0, grid="g.nc", static="s.nc", init=init, out_dir=out,
                     run=run, note=lambda _: None)
    value, why = two.own(init, blended, THETA)
    if kept:                                                        # a quarter from the inside source's ground, 600 m away
        assert why is None and value == pytest.approx([265.5, 297.5 - 0.75 * 10.4 - 0.25 * 3.9, 300.5], abs=1e-3)
        assert two.own(tmp_path / "mesh.init.outside.nc", START, THETA)[1] is None
    else:
        assert value is None and "no 2 m record" in why
