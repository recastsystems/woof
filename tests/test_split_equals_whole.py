"""Negative controls for the output auditor. No CUDA required."""
from datetime import datetime
import json

import numpy as np
import pytest

pytest.importorskip("netCDF4")
from split_equals_whole import (checkpoint, compare, expected_frames, measure,
                                netCDF4, variants, verify_placement)


def frame(out, hour=1, *, blank=False, diagnostic=True):
    path = out / "wrfout" / f"wrfout_d01_2020-01-01_{hour:02d}_00_00"
    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(path, "w") as nc:
        for name, size in zip(("west_east", "south_north", "bottom_top"), (3, 2, 5)):
            nc.createDimension(name, size)
        nc.createVariable("UP_HELI_MAX01", "f4", ("west_east",))[:] = (
            [0, 0, 0] if blank else [0, 2, 1])
        nc.createVariable("Times", "S1", ("west_east",))[:] = list("abc")
        if diagnostic:
            v = nc.createGroup("diagnostics").createVariable("packed", "i2", ("west_east",),
                                                             fill_value=-9)
            v[:] = [1, 0, -9]
            v.scale_factor = np.float32(0)
    return path


@pytest.mark.parametrize("mode", ["strict", "fast"])
def test_all_words_including_masked_diagnostics(tmp_path, mode):
    a, b = tmp_path / "a", tmp_path / "b"
    frame(a)
    path = frame(b, blank=True)
    with netCDF4.Dataset(path, "a") as nc:
        var = nc["diagnostics/packed"]
        var.set_auto_maskandscale(False)
        var[2] = 0
    result = compare(a, b, mode)
    assert not result["passed"]
    assert (result["values"], result["different"]) == (6, 3)
    report = next(iter(result["files"].values()))
    assert report["UP_HELI_MAX01"]["max_abs"] == 2
    assert report["diagnostics/packed"]["max_abs"] == 9


def test_signed_zero_nan_payload_scalar_and_uint64():
    words = np.array([0x80000000, 0x7fc00001], dtype="u4")
    other = np.array([0, 0x7fc00002], dtype="u4")
    assert measure(words.view("f4"), other.view("f4"))["different"] == 2
    assert measure(np.array(2**64 - 1, "u8"), np.array(0, "u8"))["max_abs"] == 2**64 - 1


def test_missing_file_field_and_empty_inventory(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    assert not compare(a, b, "strict")["passed"]
    frame(a)
    frame(b, diagnostic=False)
    assert not compare(a, b, "strict")["passed"]
    frame(b)
    assert compare(a, b, "strict")["passed"]
    frame(b, 2).rename(b / "auxhist2_d01_2020-01-01_02_00_00")
    assert not compare(a, b, "strict")["passed"]


def test_restart_suffix_and_missing_expected_time(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    frame(a, 1)
    frame(a, 2)
    frame(b, 2)
    t = datetime(2020, 1, 1, 1)
    config = {"experiment": {"start_time": datetime(2020, 1, 1), "run_seconds": 7200},
              "shared": {"nz": 5},
              "domain": [{"grid_id": 1, "nx": 3, "ny": 2, "history_interval_s": 3600}]}
    assert compare(a, b, "strict", after=t, expected=expected_frames(config, t))["passed"]
    config["experiment"]["run_seconds"] += 3600
    assert not compare(a, b, "strict", after=t, expected=expected_frames(config, t))["passed"]
    for gid in (1, 2):
        (a / f"gpuwmrst_d0{gid}_2020-01-01_01_00_00.npz").touch()
    assert checkpoint(a, [1, 2], datetime(2020, 1, 1, 2)).name.startswith("gpuwmrst_d01")
    with pytest.raises(ValueError):
        checkpoint(a, [1, 2, 3], datetime(2020, 1, 1, 2))


def test_verified_rank_and_mode(tmp_path):
    grids = [1, 2]
    layouts = dict(variants([0], grids, (2, 4, 8)))
    table = layouts["nests-8"]
    assert len(layouts) == 9
    assert table == {"domains": [2], "ids": [0] * 8, "count": 8}
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    placement = {"detail": {"devices": table, "grid": [2, 4], "rank_shapes": [[30, 30]] * 8},
                 "transport_report": [{"src_dev": 0, "dst_dev": 0, "actual": "local"}]}
    (evidence / "run-receipt.json").write_text(json.dumps({
        "devices": {"options": table, "grids": {"d02": placement}},
        "numerics": {"mode": "strict"}}))
    verify_placement(tmp_path, grids, table, "strict")
    for bad in (None, layouts["nests-2"], layouts["split-8"]):
        with pytest.raises(ValueError):
            verify_placement(tmp_path, grids, bad, "strict")
    with pytest.raises(ValueError):
        verify_placement(tmp_path, grids, table, "fast")


def test_column_and_series_inventory(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for root in (a, b):
        frame(root)
        (root / "20200101T010000Z.wcol").write_bytes(b"abc")
        (root / "series.wser").write_bytes(b"xyz")
    assert compare(a, b, "strict")["passed"]
    (b / "20200101T010000Z.wcol").write_bytes(b"abd")
    (b / "series.wser").write_bytes(b"xyy")
    assert len(compare(a, b, "strict")["errors"]) == 2


def test_report_detects_stale_clock_and_missing_analysis(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for root in (a, b):
        frame(root)
        health = {"final_stability": {"cfl": 0.75}, "history": [{"elapsed_seconds": 0}]}
        (root / "progress.json").write_text(json.dumps({
            "status": "PASS", "requested_run_seconds": 3600, "model_elapsed_seconds": 3600}))
        report = {"numerics": {"mode": "strict"}, "health": health, "run_seconds": 3600,
                  "input": {"authority_sha256": {"proof": "abc"}}, "status": "PASS",
                  "restart_contract": {"restart_input": None},
                  "final_state_digest": {"sha256": "abc"}}
        (root / "report.json").write_text(json.dumps(report))
    assert compare(a, b, "strict")["passed"]
    health["final_stability"]["cfl"] = 0.5
    health["history"].clear()
    (b / "report.json").write_text(json.dumps(report))
    result = compare(a, b, "strict")
    assert not result["passed"]
    assert len(result["errors"]) == 2
    assert result["diagnostics"]["final_stability/cfl"]["max_abs"] == 0.25


def test_missing_initial_frame_is_not_a_tie(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    frame(a)
    frame(b)
    config = {"experiment": {"start_time": datetime(2020, 1, 1), "run_seconds": 3600},
              "shared": {"nz": 5},
              "domain": [{"grid_id": 1, "nx": 3, "ny": 2, "history_interval_s": 3600}]}
    result = compare(a, b, "strict", expected=expected_frames(config))
    assert any("2020-01-01 00:00:00" in error for error in result["errors"])


def test_prepared_pair_requires_products_and_health_checks(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for root in (a, b):
        frame(root)
        gate = {"ok": True, "status_bits": 0}
        health = {"final_stability": {}, "history": [], "initial": gate, "final": gate}
        (root / "progress.json").write_text(json.dumps({
            "status": "PASS", "requested_run_seconds": 3600, "model_elapsed_seconds": 3600}))
        report = {"numerics": {"mode": "strict"}, "health": health, "run_seconds": 3600,
                  "input": {"authority_sha256": {"proof": "abc"}}, "status": "PASS",
                  "restart_contract": {"restart_input": None},
                  "final_state_digest": {"sha256": "abc"}}
        (root / "report.json").write_text(json.dumps(report))
    health["final"] = dict(gate, status_bits=3)
    (b / "report.json").write_text(json.dumps(report))
    result = compare(a, b, "strict", expected=[(1, datetime(2020, 1, 1, 1), (3, 2, 5))])
    for missing in ("UP_HELI_MAX02", "UP_HELI_MAX03", ".wcol", ".wser", "final/status_bits"):
        assert any(missing in error for error in result["errors"])


def test_downscale_health_steps_and_rank_proof(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    logs = []
    table = {"count": 2, "ids": [0, 0]}
    for root in (a, b):
        frame(root)
        report = {"pipeline": "archived-parent-to-native-standalone-cuda-child",
                  "result": "PASS", "child_steps": 10, "child_health": {"w_max": 15.0},
                  "boundary_clock": {"final_ticks": 60}, "placement": {"child_nx": 3}}
        (root / "report.json").write_text(json.dumps(report))
        log = root.with_suffix(".log")
        events = [{"event": "child_step", "step": 10, "w_max": 15.0, "wall_seconds": len(logs)}]
        if root == b:
            events.insert(0, {"event": "child_devices", "cards": table["ids"], "count": 2})
        log.write_text("\n".join(map(json.dumps, events)))
        logs.append(log)
    def audit():
        return compare(a, b, "strict", child_logs=logs, child_devices=table)
    assert audit()["passed"]
    events[0]["cards"] = [0, 1]
    events[1]["w_max"] = 16.0
    logs[1].write_text("\n".join(map(json.dumps, events)))
    report["boundary_clock"]["final_ticks"] = 61
    (b / "report.json").write_text(json.dumps(report))
    result = audit()
    assert not result["passed"]
    assert len(result["errors"]) == 3
    assert result["diagnostics"]["checks/0/w_max"]["max_abs"] == 1.0


@pytest.mark.parametrize("fault", ["failed", "truncated", "unidentified", "unexpected_resume", "ignored_cut"])
def test_invalid_pair_must_not_pass(tmp_path, fault):
    a, b = tmp_path / "a", tmp_path / "b"
    for root in (a, b):
        frame(root)
        progress = {"status": "PASS", "requested_run_seconds": 3600, "model_elapsed_seconds": 3600}
        info = {"numerics": {"mode": "strict"}, "status": "PASS",
                "run_seconds": 3600, "input": {"authority_sha256": {"proof": "abc"}},
                "health": {"history": [{"elapsed_seconds": 3600}], "final_stability": {}},
                "restart_contract": {"restart_input": None}, "final_state_digest": "def"}
        if fault == "unidentified":
            info["input"] = {}
        if root == b:
            if fault == "failed":
                info["status"] = "FAIL"
            if fault == "truncated":
                progress["model_elapsed_seconds"] = 300
            if fault in ("unexpected_resume", "ignored_cut"):
                info["restart_contract"] = {"restart_input": "gpuwmrst_d01_2020-01-01_00_30_00.npz",
                                            "restored_seconds": 3600}
        (root / "report.json").write_text(json.dumps(info))
        (root / "progress.json").write_text(json.dumps(progress))
    t = datetime(2020, 1, 1, 0, 30) if fault == "ignored_cut" else None
    assert not compare(a, b, "strict", after=t)["passed"]


@pytest.mark.parametrize("store", [True, False])
def test_column_provenance_is_only_text_not_tile_data(tmp_path, store):
    import struct
    from split_equals_whole import column_payload

    def write(name, *, suffix="", data=b"storm", offset=0, end=b"", units="mm"):
        path = tmp_path / name
        fields = dict(notes={"ice_pellets_total_mm": "total" + suffix}, units=units)
        size = 0
        while True:
            header = dict(index_offset=12 + size, tiles_x=1, tiles_y=1)
            if store:
                header["surface"] = dict(fields, index_offset=size + 24 + len(data))
            else:
                header.update(fields)
            raw = json.dumps(header, separators=(",", ":")).encode()
            if len(raw) == size:
                break
            size = len(raw)
        idx = struct.pack("<QI", size + 24 + offset, len(data))
        path.write_bytes((b"RWSTORE2" if store else b"RWSERIE1") + struct.pack("<I", size)
                         + raw + idx + data + (idx + b"RWSURF01" if store else b"") + end)
        return path

    suffix = " (resumed from the total at an earlier frame)"
    a, notes = column_payload(write("whole", suffix=suffix))
    b, other = column_payload(write("resume"))
    assert a == b and notes == ["ice_pellets_total_mm"] and other == []
    for changes in (dict(data=b"Storm"), dict(offset=1), dict(units="in"),
                    dict(suffix=" different method"), dict(end=b"!")):
        assert column_payload(write("changed", **changes))[0] != a


def test_native_diagnostic_series_is_a_product(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for side in (a, b):
        frame(side)
    name = "diagnostic-timeseries.json"
    rows = [dict(grid_id=g, xtime_minutes=5., diag_print=1, fields=["dpsdt"],
                 values=[0.], maxima_ij=[[2, 3]]) for g in (1, 2)]
    (a / name).write_text(json.dumps(rows))
    assert not compare(a, b, "strict")["passed"]
    (b / name).write_text(json.dumps(rows[::-1]))
    assert compare(a, b, "strict")["passed"]
    for change in (dict(grid_id=1), dict(xtime_minutes=6), dict(values=[-0.]),
                   dict(maxima_ij=[[3, 2]]), dict(fields=["other"])):
        (b / name).write_text(json.dumps([rows[0], dict(rows[1], **change)]))
        assert not compare(a, b, "fast")["passed"]


def test_enabled_native_print_cannot_be_absent_on_both_sides(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for side in (a, b):
        frame(side)
    assert not compare(a, b, "strict", diag_print=2)["passed"]


def test_resumed_transition_still_checks_parent_force_count(tmp_path):
    from split_equals_whole import diagnostic_values

    path = tmp_path / "evidence/microphysics-transitions.json"
    path.parent.mkdir()
    transition = dict(first_parent_step=3, last_parent_step=4, process_force_count=2,
                      expected_cumulative_force_count=4, parent_step_count=4)
    record = dict(status="PASS", completed_seconds=10, transitions=[transition])
    health = dict(history=[], final_stability={})
    path.write_text(json.dumps(record))
    result = diagnostic_values(tmp_path, dict(health=health, final_state_digest={}), 5)
    item = result["microphysics-transitions"]["transitions"][0]
    assert item["parent_step_count"] == 4
    assert item["process_force_count_consistent"]


@pytest.mark.parametrize("owner,attr,value", [
    ("diagnostics/packed", "scale_factor", np.float32(-0.0)),
    ("diagnostics/packed", "scale_factor", np.float32(2.0)),
    ("UP_HELI_MAX01", "units", "m"),
    ("diagnostics", "window", np.array([2, 5], dtype="i4")),
    ("", "DX", np.float32(3000)),
])
def test_metadata_drift(tmp_path, owner, attr, value):
    a, b = tmp_path / "a", tmp_path / "b"
    frame(a)
    with netCDF4.Dataset(frame(b), "a") as nc:
        (nc[owner] if owner else nc).setncattr(attr, value)
    result = compare(a, b, "fast")
    assert result["different"] == 0
    assert not result["passed"]
    assert any(attr in error for error in result["errors"])


def test_progress_marker_requires_real_frame(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for root in (a, b):
        path = frame(root)
        marker = root / "ready" / (path.name + ".json")
        marker.parent.mkdir()
        data = {"schema": "gpuwm.frame-ready/v1", "domain": 1,
                "path": str(path), "valid_time": "2020-01-01_01:00:00",
                "size_bytes": path.stat().st_size}
        marker.write_text(json.dumps(data))
    result = compare(a, b, "fast")
    assert result["passed"] and result["values"] == 6
    for key, value in (("domain", 2), ("path", "absent"),
                       ("size_bytes", 5), ("schema", "other"),
                       ("valid_time", "2020-01-01_00:00:00")):
        marker.write_text(json.dumps({**data, key: value}))
        with pytest.raises(ValueError, match="marker"):
            compare(a, b, "fast")
    marker.write_text(json.dumps(data))
    path.unlink()
    with pytest.raises(ValueError, match="marker"):
        compare(a, b, "fast")


def test_unreadable_wrfout_is_never_a_marker(tmp_path):
    path = frame(tmp_path / "a")
    frame(tmp_path / "b")
    path.write_text("{}")
    with pytest.raises(ValueError, match="Unreadable"):
        compare(tmp_path / "a", tmp_path / "b", "strict")


@pytest.mark.parametrize("fault", ["empty", "count", "grid", "staged", "ids"])
def test_rank_claim_requires_execution_evidence(tmp_path, fault):
    table = {"count": 2, "ids": [0, 1]}
    detail = {"devices": dict(table), "rank_shapes": [[25, 40], [25, 40]], "grid": [2, 1]}
    devices = {"options": table, "decision": {"road": "ranks", "detail": detail},
               "transport_report": [{"actual": "staged", "src_dev": 0, "dst_dev": 1}]}
    if fault == "empty":
        detail["rank_shapes"][1][0] = 0
    elif fault == "count":
        detail["rank_shapes"].pop()
    elif fault == "grid":
        detail["grid"] = [1, 3]
    elif fault == "staged":
        devices["transport_report"] = [{"actual": "local", "src_dev": 0, "dst_dev": 0}]
    else:
        detail["devices"] = {"count": 2, "ids": [0, 0]}
    (tmp_path / "report.json").write_text(json.dumps({
        "devices": devices, "numerics": {"mode": "fast"}}))
    with pytest.raises(ValueError):
        verify_placement(tmp_path, [1], table, "fast")


def test_uninterrupted_executor_counts(tmp_path):
    from split_equals_whole import diagnostic_values
    r = {"health": {"final_stability": {}, "history": []},
         "final_state_digest": {}, "executor": {"steps": 21, "forces": 4,
                                                "feedback_calls": 0, "pool_trim": 7}}
    counts = diagnostic_values(tmp_path, r, -1)["executor"]
    assert counts == {"steps": 21, "forces": 4, "feedback_calls": 0}
    # Process-local counters for a suffix omit the pre-restart execution.
    assert "executor" not in diagnostic_values(tmp_path, r, 1800)


@pytest.mark.parametrize("field", ["terrain_clock", "acoustic_substeps", "limits"])
def test_single_grid_clock_and_limits(tmp_path, field):
    """Same clocks as trees, recorded inside the single-grid physics section."""
    a, b = tmp_path / "whole", tmp_path / "ranked"
    for i, root in enumerate((a, b)):
        frame(root)
        physics = dict(profile="test", radiation_update_count=1, microphysics_update_count=1,
                       swdown_min_wm2=0, swdown_max_wm2=1, rainnc_max_mm=0,
                       surface_radiation_policy={}, surface_radiation_carriers={})
        health = dict(final_stability={}, history=[])
        (health if field == "limits" else physics)[field] = {"value": 4 + i}
        record = dict(numerics={"mode": "strict"}, health=health, physics=physics,
                      run_seconds=3600, status="PASS", final_state_digest={},
                      input={"authority_sha256": "same"}, restart_contract={})
        (root / "report.json").write_text(json.dumps(record))
        (root / "progress.json").write_text(json.dumps({
            "status": "PASS", "requested_run_seconds": 3600, "model_elapsed_seconds": 3600}))
    result = compare(a, b, "strict")
    assert not result["passed"]
    assert any(field in key and row["max_abs"] == 1 for key, row in result["diagnostics"].items())


@pytest.mark.parametrize("tree", [False, True])
def test_restart_must_come_from_requested_run(tmp_path, tree):
    # Both checkpoints have a valid clock. Only one is the crossing under test.
    report = tmp_path / ("evidence/run-receipt.json" if tree else "report.json")
    report.parent.mkdir(exist_ok=True)
    filename = "gpuwmrst_d01_2020-01-01_00_30_00.npz"
    requested = tmp_path / "split" / filename
    recorded = tmp_path / "whole" / filename
    report.write_text(json.dumps({"numerics": {"mode": "strict"},
                                  "restart_contract": {"restart_input": str(recorded)}}))
    grids = [1, 2] if tree else [1]
    with pytest.raises(ValueError, match="restart source"):
        verify_placement(tmp_path, grids, None, "strict", restart=requested)
    verify_placement(tmp_path, grids, None, "strict", restart=recorded)


@pytest.mark.parametrize("missing", ["microphysics-transitions", "stability-recovery"])
def test_matching_tree_evidence_omissions_fail(tmp_path, missing):
    roots = (tmp_path / "a", tmp_path / "b")
    for root in roots:
        frame(root)
        d = root / "evidence"
        d.mkdir()
        info = {"numerics": {"mode": "strict"}, "status": "PASS",
                "experiment": {"run_seconds": 3600}, "input": {"authority_sha256": {"proof": "abc"}},
                "health": {"history": [{"elapsed_seconds": 3600}], "final_stability": {}},
                "restart_contract": {"restart_input": None}, "final_state_digest": "def"}
        (d / "run-receipt.json").write_text(json.dumps(info))
        (d / "progress.json").write_text(json.dumps({
            "status": "PASS", "requested_run_seconds": 3600, "model_elapsed_seconds": 3600}))
        for product in ("microphysics-transitions", "stability-recovery"):
            if product != missing:
                (d / (product + ".json")).write_text('{"status":"PASS"}')
    result = compare(*roots, "strict")
    assert not result["passed"]
    assert any(missing in msg for msg in result["errors"])
    for root in roots:
        (root / "evidence" / (missing + ".json")).write_text('{"status":"PASS"}')
    assert compare(*roots, "strict")["passed"]
