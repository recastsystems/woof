"""Mutation controls for the opt-in restart proof. No GPU or model inputs."""
from datetime import datetime
import importlib.util
from pathlib import Path
import shutil
import subprocess

import pytest


def _load():
    path = Path(__file__).with_name("restart_equivalence.py")
    spec = importlib.util.spec_from_file_location("restart_proof", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


proof = _load()
CUT = datetime(2026, 1, 2, 1)


@pytest.fixture(scope="module")
def comparator(tmp_path_factory):
    if not all(shutil.which(cmd) for cmd in ("rustc", "ncgen", "nc-config")):
        pytest.skip("requires Rust, libnetcdf development files and ncgen")
    exe = tmp_path_factory.mktemp("compiled") / "words"
    subprocess.run(["rustc", "--edition=2021", Path(__file__).with_name("restart_words.rs"),
                    "-o", exe], check=True)
    return exe


def field(root, name, zero="0.", variable="rain"):
    root.mkdir(exist_ok=True)
    data = "netcdf proof { dimensions: x=2; variables: float " + variable + "(x); data: "
    subprocess.run(["ncgen", "-o", root / name], text=True, check=True,
                   input=data + variable + " = 1., " + zero + "; }")
    return root / name


def test_signed_zero_and_diagnostic(comparator, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    field(a, FRAME.replace("02_02", "02_00"))
    for root in (a, b):
        field(root, FRAME)
        field(root, DIAG)
    row = proof.compare(comparator, a, b, CUT)
    assert row["numeric_values"] == 4 and row["differences"] == 0
    field(b, DIAG, "-0.")
    row = proof.compare(comparator, a, b, CUT)
    assert row["differences"] == 1
    assert row["files"][DIAG]["fields"]["rain"][3].startswith("1 ")
    field(b, DIAG, variable="lost")
    with pytest.raises(ValueError, match="field inventory"):
        proof.compare(comparator, a, b, CUT)


def test_empty_missing_extra_and_alias(comparator, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    with pytest.raises(ValueError, match="no history"):
        proof.compare(comparator, a, b, CUT)
    path = field(a, FRAME)
    with pytest.raises(ValueError, match="missing"):
        proof.compare(comparator, a, b, CUT)
    (b / FRAME).hardlink_to(path)
    with pytest.raises(ValueError, match="same input"):
        proof.compare(comparator, a, b, CUT)
    field(b, DIAG)
    with pytest.raises(ValueError, match="extra"):
        proof.compare(comparator, a, b, CUT)


FRAME = "history.2026-01-02_02.00.00.nc"
DIAG = "diag.2026-01-02_01.30.00.nc"


def test_unique_absolute_and_lead_checkpoint(tmp_path):
    start = datetime(2026, 1, 1, 23)
    seal = tmp_path / "checkpoint.2026-01-02_01.00.00.pkl"
    seal.touch()
    assert proof.checkpoint(tmp_path, start, 2) == seal
    with pytest.raises(ValueError):
        proof.checkpoint(tmp_path, start, 3)
    (tmp_path / "checkpoint.f002.pkl").touch()
    with pytest.raises(ValueError):
        proof.checkpoint(tmp_path, start, 2)


def test_vertical_grid_compared_at_every_cut(comparator, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for root in (a, b):
        field(root, FRAME)
        field(root / "meta", "zgrid.nc", variable="zgrid")
    row = proof.compare(comparator, a, b, CUT)
    assert row["numeric_values"] == 4 and row["differences"] == 0
    field(b / "meta", "zgrid.nc", "-0.", variable="zgrid")
    assert proof.compare(comparator, a, b, CUT)["differences"] == 1
    (b / "checkpoint.f002.pkl.partial").touch()
    with pytest.raises(ValueError, match="unpublished"):
        proof.inventory(b)


def test_same_omission_on_both_legs(comparator, tmp_path, monkeypatch):
    import sys

    a, b = tmp_path / "a", tmp_path / "b"
    for root in (a, b):
        field(root, FRAME)
    glob = FRAME.split("2026")[0] + "*"
    diag = DIAG.split("2026")[0] + "*"

    def check(label, *extra):
        monkeypatch.setattr(sys, "argv", [
            "restart_equivalence.py", "--start", "2026-01-02T00", "--hours", "1",
            "--mode", "strict", "--out", str(tmp_path / label), "--binary", str(comparator),
            "--compare", str(a), str(b), "--expect", glob + "=120", *extra])
        return proof.main()

    with pytest.raises(ValueError, match="expected minutes"):
        check("missing", "--expect", diag + "=90")
    with pytest.raises(ValueError, match="missing required"):
        check("layer", "--require", glob + "=rain,rotation")
    for root in (a, b):
        field(root, DIAG)
    assert check("valid", "--expect", diag + "=90", "--require", glob + "=rain") == 0


def test_native_receipt_checks_origin_and_completed_steps(tmp_path):
    import json
    from types import SimpleNamespace

    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    run = {"completed": True, "steps_requested": 30, "steps_completed": 30,
           "clock_offset_seconds": 0}
    (a / "native-physics-receipt.json").write_text(json.dumps(run))

    def check(mode="strict", *, suffix=None, **changes):
        for root, hour, steps in ((a, 0, 30), (b, 1, 20)):
            request = dict(numerics=dict(mode=mode), initial_time="2026-01-02_00:00:00",
                           start=f"2026-01-02_0{hour}:00:00", stop="2026-01-02_03:00:00",
                           dt="360", steps=steps)
            if root == b and suffix:
                request.update(suffix)
            (root / "native-physics-request.json").write_text(json.dumps(request))
        (b / "native-physics-receipt.json").write_text(json.dumps({**run, **changes}))
        row = dict(files={}, cut=CUT.isoformat(), start="2026-01-02T00:00:00")
        proof.check_extra(SimpleNamespace(mode="strict"), a, b, row)

    with pytest.raises(ValueError, match="offset"):
        check()
    run = {"completed": True, "steps_requested": 20, "steps_completed": 20,
           "clock_offset_seconds": 3600}
    check()
    with pytest.raises(ValueError, match="incomplete"):
        check(steps_completed=19)
    with pytest.raises(ValueError, match="clock"):
        check(steps_requested=10, steps_completed=10,
              suffix=dict(stop="2026-01-02_02:00:00", steps=10))
    with pytest.raises(ValueError, match="clock"):
        check(suffix=dict(initial_time="2026-01-01_00:00:00"))
    with pytest.raises(ValueError, match="clock"):
        check(steps_requested=40, steps_completed=40, suffix=dict(steps=40, dt="180"))
    with pytest.raises(ValueError, match="mode"):
        check(mode="fast")


def test_column_receipt_checks_checkpoint_time_mode_and_completion(tmp_path):
    import json
    from types import SimpleNamespace

    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    saved = dict(step=10, valid_time="2026-01-02_01:00:00", checkpoint_sha256="1" * 64)
    start = "2026-01-02T00:00:00"

    def emit(path, checkpoint, *, mode="strict", done=30):
        step = 0 if checkpoint is None else checkpoint["step"]
        run = dict(steps_requested=30, steps_executed=done, refusal=None,
                   schedule=dict(start_time=start.replace("T", "_"), dt_seconds=360),
                   jedi_contract=dict(restart=checkpoint, start_step=step))
        driver = dict(status="passed", forecast=run)
        proof_file = dict(status="passed", driver_receipt=driver, numerics=dict(mode=mode))
        (path / "forecast-receipt.json").write_text(json.dumps(proof_file))

    def check(restart=saved, **opts):
        emit(b, restart, **opts)
        row = dict(files={}, cut=CUT.isoformat(), start=start)
        proof.check_extra(SimpleNamespace(mode="strict"), a, b, row)
        return row

    emit(a, None)
    with pytest.raises(ValueError, match="checkpoint"):
        check(None)
    with pytest.raises(ValueError, match="checkpoint"):
        check(dict(saved, step=9))
    with pytest.raises(ValueError, match="checkpoint"):
        check(dict(saved, valid_time="2026-01-02_02:00:00"))
    with pytest.raises(ValueError, match="mode"):
        check(mode="fast")
    with pytest.raises(ValueError, match="incomplete"):
        check(done=29)
    assert check()["column"][1]["start_step"] == 10


    def ledger(path, first, *, lost_call=0):
        with (path / "step-receipts.jsonl").open("w") as out:
            for step in range(first, 31):
                counts = {"radiation": step - lost_call}
                backend = dict(arwen_step_index=step, cadence=dict(call_counts=counts),
                               gwdo=dict(committed_calls=step),
                               start_time_seconds=360*(step-1), end_time_seconds=360*step,
                               lagged_heating=dict(carried=step > 1))
                print(json.dumps(dict(step=step, seconds=step/first, backend=backend,
                                      recovery=dict(time_seconds=step*360))), file=out)

    ledger(a, 1)
    ledger(b, 11, lost_call=1)
    with pytest.raises(ValueError, match="physics.*step 11"):
        check()
    ledger(b, 12)
    with pytest.raises(ValueError, match="expected step 11"):
        check()
    ledger(b, 11)
    assert check()["column_physics"]["steps"] == 20


def test_partial_slab_signed_zero_and_plane_offset(comparator, tmp_path):
    nc = pytest.importorskip("netCDF4")
    paths = [tmp_path / name for name in ("a.nc", "b.nc")]
    for index, path in enumerate(paths):
        with nc.Dataset(path, "w", format="NETCDF4_CLASSIC") as data:
            data.createDimension("t", 2)
            data.createDimension("cell", 51684)
            data.createDimension("level", 55)
            v = data.createVariable("value", "f4", ("t", "cell", "level"))
            v[:] = 0.
            if index:
                v[1, 40000, 17] = -0.
                v[1, -1, -1] = 1.
    _, count, failed, first = proof.netcdf(comparator, *paths)["value"]
    assert (count, failed) == (2 * 51684 * 55, 2)
    assert first.startswith(str((51684 + 40000) * 55 + 17) + " ")


@pytest.mark.parametrize("change", ["rain:scale_factor = 2.f", "rain:add_offset = 1.f",
                                    "rain:_FillValue = -1s", 'rain:units = "m"', ":DX = 9000.f"])
def test_identical_words_with_changed_interpretation_fail(comparator, tmp_path, change):
    a, b = tmp_path / "a", tmp_path / "b"
    for root, attributes in ((a, ""), (b, change + ";")):
        root.mkdir()
        cdl = ("netcdf proof { dimensions: x=2; variables: short rain(x); "
               + attributes + " data: rain=1,2; }")
        subprocess.run(["ncgen", "-o", root / FRAME], input=cdl, text=True, check=True)
    with pytest.raises(ValueError, match="attribute"):
        proof.compare(comparator, a, b, CUT)
