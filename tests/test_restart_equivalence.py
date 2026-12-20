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


FRAME = "wrfout_d01_2026-01-02_02_00_00"
DIAG = "wrfxtrm_d01_2026-01-02_01_30_00"


def test_stochastic_state_and_spectrum(tmp_path):
    import numpy as np

    def save(name, step, sign):
        path = tmp_path / name
        state = ('{"ensemble_stochastic":{"step":%d}}' % step).encode()
        np.savez(path, **{"__gpuwm_restart_header__": np.frombuffer(state, dtype="u1"),
                          "stochastic/sppt": np.array([sign], dtype="<f4")})
        return path

    ref = save("a.npz", 12, 0.)
    bad = save("b.npz", 12, -0.)
    assert proof.archive_compare(ref, bad, stochastic=True)["stochastic/sppt.npy"][2] == 1
    skew = save("c.npz", 13, 0.)
    with pytest.raises(ValueError, match="stochastic metadata"):
        proof.archive_compare(ref, skew, stochastic=True)


def test_interrupt_roster_after_matching_seal(tmp_path):
    import json
    import sys
    import time

    if not sys.platform.startswith("linux"):
        pytest.skip("Linux forecast process tree")
    # A simulated worker publishes a flag once its parent dies unless the
    # interruption reaches the worker first. It watches its parent rather than
    # a fixed sleep, so a slow interruption on a loaded host cannot let it
    # write while the roster still runs. It exits promptly even on test failure.
    worker = ("import os,pathlib,time\nparent, end = os.getppid(), time.monotonic() + 60\n"
              "while os.getppid() == parent and time.monotonic() < end: time.sleep(.01)\n"
              "pathlib.Path('late-write').touch()")
    script = """
import json, pathlib, subprocess, sys, time
p = subprocess.Popen([sys.executable, '-c', sys.argv[1]])
seal = pathlib.Path('ensemble-restart.json')
for hour in [1, 2]:
    temp = seal.with_suffix('.writing')
    temp.write_text(json.dumps(dict(members=[dict(status='checkpoint',
                         model_elapsed_seconds=hour*3600)])))
    temp.replace(seal)
    time.sleep(.17)
p.wait()
"""
    # sys.argv[1] as seen by the worker launcher is the worker code.
    proof.interrupt_after_seal(tmp_path, 2, [sys.executable, "-c",
        "import os,sys; os.chdir(sys.argv.pop(1));" + script, str(tmp_path), worker])
    record = json.loads((tmp_path / "interruption.json").read_text())
    assert record["hour"] == 2 and record["returncode"] == -9
    assert record["members"][0]["model_elapsed_seconds"] == 7200
    time.sleep(.8)
    assert not (tmp_path / "late-write").exists()
    assert len(record["killed_pids"]) == 2


def test_no_kill_receipt_if_process_finishes(tmp_path):
    import sys

    with pytest.raises(RuntimeError, match="no matching durable roster"):
        proof.interrupt_after_seal(tmp_path, 2, [sys.executable, "-c", "pass"])
    assert not (tmp_path / "interruption.json").exists()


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


def test_forecast_receipt_requires_actual_requested_restart(tmp_path):
    import json

    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    run = {"status": "PASS", "numerics": {"mode": "strict"}, "run_seconds": 10800,
           "restart_contract": {"restart_input": None, "restored_seconds": None}}
    (a / "report.json").write_text(json.dumps(run))
    checkpoint = "gpuwmrst_d01_2026-01-02_01_00_00__abc.npz"

    def check(**changes):
        (b / "report.json").write_text(json.dumps({**run, **changes}))
        row = dict(cut=CUT.isoformat(), start="2026-01-02T00:00:00")
        proof.compare_state(a, b, row, "strict")

    with pytest.raises(ValueError, match="restart"):
        check()
    run["restart_contract"] = {"restart_input": checkpoint, "restored_seconds": 3600}
    check()
    with pytest.raises(ValueError, match="status"):
        check(status="FAIL")
    with pytest.raises(ValueError, match="restart"):
        check(restart_contract={"restart_input": checkpoint, "restored_seconds": 7200})
    # A tree receipt names the checkpoint without a separate elapsed field.
    check(restart_contract={"restart_input": checkpoint})
    with pytest.raises(ValueError, match="restart"):
        check(restart_contract={"restart_input": checkpoint.replace("_01_00", "_02_00")})


def test_tree_duration_must_match(tmp_path):
    import json

    for label, duration, handle in (("a", 10800, None), ("b", 14400, "gpuwmrst_d01_2026-01-02_01_00_00.npz")):
        root = tmp_path / label
        root.mkdir()
        doc = dict(status="PASS", numerics=dict(mode="strict"), experiment=dict(run_seconds=duration),
                   restart_contract=dict(restart_input=handle))
        (root / "report.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="forecast lengths"):
        proof.compare_state(tmp_path / "a", tmp_path / "b",
                            dict(start="2026-01-02T00:00:00", cut=CUT.isoformat()), "strict")


@pytest.mark.parametrize("nested", [True, False])
def test_roster_needs_interruption_and_bound_pool(tmp_path, nested):
    import json
    from types import SimpleNamespace

    a, b = tmp_path / "original", tmp_path / "resumed"
    for root in (a, b):
        member = root / "members/m7"
        pool = member / "pool"
        pool.mkdir(parents=True)
        index = dict(member_index=0, frames=[])
        for key in ("coordinates.nc", "frame_2026-01-02_02-00-00.nc"):
            path = pool / key
            path.write_bytes(b"sample")
            link = dict(path=key, sha256=proof.file_hash(path))
            if key == "coordinates.nc":
                index["coordinates"] = link
            else:
                index["frames"].append(dict(**link, valid_time="2026-01-02_02:00:00", fields=["rain"]))
        (pool / "pool.json").write_text(json.dumps(index))
        record = dict(outcome="succeeded", row="m7", member_index=0,
                      pool=dict(path="pool", index_sha256=proof.file_hash(pool / "pool.json")))
        (member / "roster-member.json").write_text(json.dumps(record))

    path = Path("run" if nested else ".") / "members/member-0000/report.json"
    state = dict(status="PASS", numerics=dict(mode="strict"), run_seconds=7200,
                 restart_contract=dict(restart_input=None),
                 physics=dict(radiation_update_count=12),
                 final_state_digest=dict(sha256="a" * 64, array_count=2))
    for root in (a, b):
        (root / path).parent.mkdir(parents=True)
    (a / path).write_text(json.dumps(state))
    state["restart_contract"] = dict(restart_input="gpuwmrst_d01_2026-01-02_01_00_00.npz",
                                     restored_seconds=3600)

    def run(**changes):
        (b / path).write_text(json.dumps({**state, **changes}))
        row = dict(start="2026-01-02T00:00:00", cut=CUT.isoformat(), differences=0)
        proof.check_extra(SimpleNamespace(kill_roster=True, stochastic=False, mode="strict"), a, b, row)
        return row["differences"]

    with pytest.raises(ValueError, match="interruption"):
        run()
    event = dict(hour=1, seal=str(b / "ensemble-restart.json"), killed_pids=[7482], returncode=-9,
                 members=[dict(status="checkpoint", model_elapsed_seconds=3600)])
    (b.parent / "interruption.json").write_text(json.dumps(event))
    assert run() == 0
    assert run(physics=dict(radiation_update_count=0)) == 1
    assert run(final_state_digest=dict(sha256="b" * 64, array_count=2)) == 1
    with pytest.raises(ValueError, match="restart"):
        run(restart_contract=dict(restart_input=None))
    with pytest.raises(ValueError, match="member report"):
        (a / path).unlink()
        run()
    (a / path).write_text(json.dumps({**state, "restart_contract": dict(restart_input=None)}))
    event["seal"] = str(b / "run" / "ensemble-restart.json")
    (b.parent / "interruption.json").write_text(json.dumps(event))
    run()
    event["seal"] = str(a / "run" / "ensemble-restart.json")
    (b.parent / "interruption.json").write_text(json.dumps(event))
    with pytest.raises(ValueError, match="interruption"):
        run()
    event["seal"] = str(b / "ensemble-restart.json")
    event["hour"] = 2
    (b.parent / "interruption.json").write_text(json.dumps(event))
    with pytest.raises(ValueError, match="interruption"):
        run()
    event["hour"] = 1
    (b.parent / "interruption.json").write_text(json.dumps(event))
    (b / "members/m7/pool/frame_2026-01-02_02-00-00.nc").write_bytes(b"stale")
    with pytest.raises(ValueError, match="pool"):
        run()


def test_reports_compare_each_child_and_only_continued_health(tmp_path):
    import json

    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    digest = dict(sha256="a" * 64, array_count=2)
    run = dict(status="PASS", numerics=dict(mode="strict"), experiment=dict(run_seconds=10800),
               restart_contract=dict(restart_input=None),
               physics=dict(radiation_update_count=12),
               lateral_boundary_hydrometeors=dict(intervals_served=3),
               final_state_digest=dict(d01=digest, d02=digest),
               health=dict(history=[dict(elapsed_seconds=t, w_max=0.) for t in (0., 5400.)]))
    (a / "report.json").write_text(json.dumps(run))
    run.update(restart_contract=dict(restart_input="gpuwmrst_d01_2026-01-02_01_00_00.npz"),
               health=dict(history=run["health"]["history"][1:]))

    def check(**changes):
        (b / "report.json").write_text(json.dumps({**run, **changes}))
        row = dict(start="2026-01-02T00:00:00", cut=CUT.isoformat(), differences=0)
        proof.compare_state(a, b, row, "strict")
        return row["differences"]

    assert check() == 0
    assert check(physics=dict(radiation_update_count=8)) == 1
    assert check(lateral_boundary_hydrometeors=dict(intervals_served=2)) == 1
    assert check(health=dict(history=[dict(elapsed_seconds=5400., w_max=-0.)])) == 1
    assert check(final_state_digest=dict(d01=digest, d02=dict(digest, sha256="b" * 64))) == 1


def test_diagnostic_json_keeps_grids_clocks_and_signs(tmp_path):
    import json
    from types import SimpleNamespace

    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    name = "diagnostic-timeseries.json"
    frames = [dict(grid_id=g, xtime_minutes=t, values=[0., 2.]) for g in (1, 2) for t in (40., 60., 80.)]
    (a / name).write_text(json.dumps(frames))

    def check(items):
        (b / name).write_text(json.dumps(items))
        row = dict(start="2026-01-02T00:00:00", cut=CUT.isoformat(), differences=0)
        proof.check_extra(SimpleNamespace(mode="strict", stochastic=False, kill_roster=False), a, b, row)
        return row["differences"]

    assert check([frames[2], frames[5]]) == 0
    assert check([frames[2], dict(frames[5], values=[-0., 2.])]) == 1
    with pytest.raises(ValueError, match="diagnostic"):
        check([frames[2]])
    with pytest.raises(ValueError, match="diagnostic"):
        check([frames[2], frames[5], frames[2]])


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


@pytest.mark.parametrize("nested", [False, True])
def test_roster_checks_all_point_tiles(tmp_path, nested):
    import json
    import struct

    left, right = tmp_path / "a", tmp_path / "b"
    root = Path("run/columns" if nested else "columns")
    suffix = root / "members/member-0000/d01/20260102T020000Z.wcol"

    def tile(payload):
        doc = dict(index_offset=0, tiles_x=1, tiles_y=1)
        while doc["index_offset"] != len(json.dumps(doc)) + 12:
            doc["index_offset"] = len(json.dumps(doc)) + 12
        header = json.dumps(doc).encode()
        return (b"RWSTORE2" + struct.pack("<I", len(header)) + header
                + struct.pack("<QI", len(header) + 24, len(payload)) + payload)

    def audit():
        row = dict(cut=CUT.isoformat(), differences=0)
        proof.compare_columns(left, right, row, in_place=True)
        return row["differences"]

    for folder in (left, right):
        (folder / suffix).parent.mkdir(parents=True)
    (left / suffix).write_bytes(tile(b"abc"))
    with pytest.raises(ValueError, match="column inventory"):
        audit()
    (right / suffix).write_bytes(tile(b"abc"))
    assert audit() == 0
    (right / suffix).write_bytes(tile(b"abb"))
    assert audit() == 1
