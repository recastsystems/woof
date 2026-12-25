"""The GPU recentre (woof.hex.recentre): centre, spread, rim taper, boundary frame, receipts, refusals."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from netCDF4 import Dataset
import pytest

cupy = pytest.importorskip("cupy")  # a host without CuPy skips this module by name (the CPU leg collects it)

from woof.hex.ensemble import EnsembleRefusal, recenter
from woof.hex.lbc_stream import READY, checked_marker
from woof.hex.recentre import (FIELD_KINDS, RecentreRefusal, check_arguments, recentre_ensemble, recentre_files,
                              rim_weights)

CELLS, EDGES, LEVELS = 8, 9, 3
#: bdyMaskCell of the eight cells: two interior, five relaxation rows (1 innermost .. 5 outermost), one specified.
MASK_CELL = [0, 0, 1, 2, 3, 4, 5, 7]
MASK_EDGE = [0, 0, 0, 1, 3, 5, 6, 7, 7]
START = "2026-12-07_00:00:00"


def stamp(ds, clock):
    ds.createVariable("xtime", "S1", ("Time", "StrLen"))[0] = np.frombuffer(clock.encode().ljust(64), dtype="S1")


def state(path, offset=0.0, *, rim=True, qc=0.0, nc=0.0, clock=START, zgrid=1.0, qv=0.008):
    rng = np.random.default_rng(int(offset * 1000) % 2**31)
    with Dataset(path, "w") as ds:
        for name, size in (("Time", None), ("nCells", CELLS), ("nEdges", EDGES), ("nVertLevels", LEVELS),
                           ("nVertLevelsP1", LEVELS + 1), ("nSoilLevels", 2), ("StrLen", 64)):
            ds.createDimension(name, size)
        ds.createVariable("indexToCellID", "i4", ("nCells",))[:] = np.arange(1, CELLS + 1)
        ds.createVariable("indexToEdgeID", "i4", ("nEdges",))[:] = np.arange(1, EDGES + 1)
        ds.createVariable("zgrid", "f4", ("nCells", "nVertLevelsP1"))[:] = zgrid
        ds.createVariable("rho_base", "f4", ("Time", "nCells", "nVertLevels"))[:] = 1.0
        ds.createVariable("theta_base", "f4", ("Time", "nCells", "nVertLevels"))[:] = 300.0
        if rim:
            ds.createVariable("bdyMaskCell", "i4", ("nCells",))[:] = MASK_CELL
            ds.createVariable("bdyMaskEdge", "i4", ("nEdges",))[:] = MASK_EDGE
        stamp(ds, clock)
        cell3 = ("Time", "nCells", "nVertLevels")
        for name, dims, base in (("theta", cell3, 290.0), ("rho", cell3, 1.1), ("qv", cell3, qv),
                                 ("qc", cell3, qc), ("nc", cell3, nc), ("u", ("Time", "nEdges", "nVertLevels"), 5.0),
                                 ("w", ("Time", "nCells", "nVertLevelsP1"), 0.0),
                                 ("surface_pressure", ("Time", "nCells"), 100000.0),
                                 ("tslb", ("Time", "nCells", "nSoilLevels"), 280.0),
                                 ("relhum", cell3, 50.0)):
            shape = [1] + [len(ds.dimensions[d]) for d in dims[1:]]
            scale = {"qv": 1e-3, "qc": 0.0, "nc": 0.0, "surface_pressure": 100.0, "rho": 0.01}.get(name, 1.0)
            ds.createVariable(name, "f4", dims)[:] = base + offset * scale + scale * rng.standard_normal(shape)
    return Path(path)


def frame(path, init, clock=START, shift=0.0):
    """A boundary frame whose values are the start's plus ``shift`` (the case-9 frame of the start's own source)."""
    with Dataset(init) as src, Dataset(path, "w") as ds:
        for name in ("Time", "nCells", "nEdges", "nVertLevels", "nVertLevelsP1", "StrLen"):
            ds.createDimension(name, None if name == "Time" else len(src.dimensions[name]))
        stamp(ds, clock)
        for name in ("theta", "rho", "qv", "qc", "nc", "u", "w"):
            ds.createVariable(f"lbc_{name}", "f4", src[name].dimensions)[:] = src[name][:] + (
                shift if name in ("theta", "u") else 0.0)
    return Path(path)


def read(path, name):
    with Dataset(path) as ds:
        return np.asarray(ds[name][:], dtype=np.float64)


def members(tmp_path, count=3, **kw):
    return [state(tmp_path / f"x{i}.nc", offset=i - 1.0, **kw) for i in range(count)]


def test_rim_weights_follow_mpas_numbering():
    w = rim_weights(np.array(MASK_CELL), n_relax=5)
    assert w.tolist() == pytest.approx([1, 1, 5 / 6, 4 / 6, 3 / 6, 2 / 6, 1 / 6, 0])


def test_global_mesh_is_centred_on_the_analysis_with_the_members_spread(tmp_path):
    xs = members(tmp_path, rim=False)
    a = state(tmp_path / "a.nc", offset=4.0, rim=False)
    out = [tmp_path / f"o{i}.nc" for i in range(3)]
    facts = recentre_files(xs, a, out, humidity="specific")
    assert not facts["rim"]["tapered"]
    for name in ("theta", "rho", "u", "w", "surface_pressure", "qv", "tslb"):
        result = [read(p, name) for p in out]
        source = [read(p, name) for p in xs]
        assert np.allclose(sum(result) / 3, read(a, name), rtol=0, atol=1e-4 * max(1, abs(read(a, name)).max()))
        kept = np.ones_like(result[0]) if name != "w" else updraft_share(xs, a)
        assert np.allclose(result[2] - result[0], kept * (source[2] - source[0]), rtol=0, atol=1e-3)
    assert facts["spread_before"]["theta"] == pytest.approx(facts["spread_after"]["theta"], rel=1e-5)
    assert read(out[0], "relhum").tolist() == read(a, "relhum").tolist()      # not a table row: the analysis's


def updraft_share(paths, analysis):
    """What is kept of the members' vertical-wind departures: no result over 1 m/s past what one of the starts has."""
    a, xs = read(analysis, "w"), np.stack([read(path, "w") for path in paths])
    step = xs - xs.mean(axis=0)
    top, low = np.maximum(a, xs.max(axis=0)) + 1.0 - a, a - np.minimum(a, xs.min(axis=0)) + 1.0
    return np.minimum(1.0, np.min(np.where(step > 0, top, low) / np.maximum(np.abs(step), 1e-30), axis=0))


def reference(paths, analysis, humidity):
    """The pre-GPU numpy recentre (the earlier ensemble.recenter), kept here as the referee."""
    logged = ("qv", "qc", "qr", "qi", "qs", "qg", "snow", "snowh") if humidity == "relative" else ()
    fields = ("theta", "rho", "qv", "qc", "u", "w", "surface_pressure", "tslb")
    rows = []
    for path in paths:
        rows.append({})
    for name in fields:
        mean = np.zeros_like(read(analysis, name))
        for path in paths:
            value = read(path, name)
            mean += (np.maximum(value, 0.0) if name in logged else value) / len(paths)
        for row, path in zip(rows, paths):
            if name in logged:
                member = np.maximum(read(path, name), 0.0)
                lean = 0.0 if name == "qv" else np.maximum(read(analysis, name), 0.0)      # cloud: not all to one member
                ratio = np.divide(member + lean, mean + lean, out=np.ones_like(member), where=mean + lean > 0)
                row[name] = (np.maximum(read(analysis, name), 0.0) * ratio).astype(np.float32)
            else:
                with Dataset(analysis) as base, Dataset(path) as ds:
                    value = np.asarray(base[name][:]).astype(np.float64) + np.asarray(ds[name][:]) - mean
                if name == "w":
                    share = updraft_share(paths, analysis)
                    value = np.where(share < 1.0, read(analysis, name) + share * (read(path, name) - mean), value)
                row[name] = value.astype(np.float32)
    return rows


@pytest.mark.parametrize("humidity", ["additive", "relative"])
def test_global_door_recenter_is_the_numpy_referee_word_for_word(tmp_path, humidity):
    xs = members(tmp_path, rim=False, qc=1e-4)
    a = state(tmp_path / "a.nc", offset=2.0, rim=False, qc=2e-4)
    got = recenter(xs, a, tmp_path / "out", humidity=humidity)
    assert (tmp_path / "out" / "recentre-receipt.json").is_file()
    for row, path in zip(reference(xs, a, humidity), got):
        with Dataset(path) as ds:
            for name, value in row.items():
                same = np.array_equal if name != "w" else (lambda x, y: np.allclose(x, y, rtol=0, atol=1e-6))
                assert same(np.asarray(ds[name][:]), value), name


def test_rim_taper_and_first_boundary_frame(tmp_path):
    xs = members(tmp_path)
    a = state(tmp_path / "a.nc", offset=3.0)
    frames = [frame(tmp_path / f"lbc{i}.nc", x, shift=0.5) for i, x in enumerate(xs)]
    out = [tmp_path / f"o{i}.nc" for i in range(3)]
    fout = [tmp_path / f"f{i}.nc" for i in range(3)]
    facts = recentre_files(xs, a, out, humidity="relative", lbc_frames=list(zip(frames, fout)))
    assert facts["rim"]["tapered"] and facts["rim"]["interior_cells"] == 2
    wc, we = rim_weights(np.array(MASK_CELL)), rim_weights(np.array(MASK_EDGE))
    mean = {n: sum(read(x, n) for x in xs) / 3 for n in ("theta", "u")}
    for x, o, f0, f1 in zip(xs, out, frames, fout):
        for name, w in (("theta", wc), ("u", we)):
            full = read(a, name) + read(x, name) - mean[name]
            want = read(x, name) + w[None, :, None] * (full - read(x, name))
            assert np.allclose(read(o, name), want, rtol=0, atol=2e-4)
            spec = w == 0
            assert np.array_equal(read(o, name)[:, spec], read(x, name)[:, spec])          # specified rows: member
            # The frame moves with its start: frame - start is the member's own everywhere.
            assert np.allclose(read(f1, f"lbc_{name}") - read(o, name), read(f0, f"lbc_{name}") - read(x, name),
                               rtol=0, atol=2e-4)
    assert facts["spread_interior_before"]["theta"] == pytest.approx(facts["spread_interior_after"]["theta"], rel=1e-5)


def test_dry_members_take_the_analysis_cloud_and_its_counts(tmp_path):
    xs = members(tmp_path, qc=0.0, nc=0.0)
    a = state(tmp_path / "a.nc", offset=0.5, qc=1e-3, nc=1e8)
    frames = [frame(tmp_path / f"lbc{i}.nc", x) for i, x in enumerate(xs)]
    out = [tmp_path / f"o{i}.nc" for i in range(3)]
    fout = [tmp_path / f"f{i}.nc" for i in range(3)]
    recentre_files(xs, a, out, lbc_frames=list(zip(frames, fout)))
    wc = rim_weights(np.array(MASK_CELL))
    for o, f1 in zip(out, fout):
        for name in ("qc", "nc"):
            got = read(o, name)
            assert np.allclose(got, wc[None, :, None] * read(a, name), rtol=1e-6, atol=0)
            assert got.min() >= 0 and read(f1, f"lbc_{name}").min() >= 0
        assert np.allclose(read(f1, "lbc_qc"), read(o, "qc"), rtol=1e-6, atol=0)


def test_specific_humidity_below_zero_is_refused_and_relative_holds(tmp_path):
    xs = [state(tmp_path / "x0.nc", qv=0.010, rim=False), state(tmp_path / "x1.nc", qv=0.002, rim=False)]
    a = state(tmp_path / "a.nc", qv=0.0005, rim=False)
    with pytest.raises(RecentreRefusal, match="recenter-humidity relative"):
        recentre_files(xs, a, [tmp_path / "s0.nc", tmp_path / "s1.nc"], humidity="specific")
    recentre_files(xs, a, [tmp_path / "r0.nc", tmp_path / "r1.nc"], humidity="relative")
    assert read(tmp_path / "r0.nc", "qv").min() >= 0 and read(tmp_path / "r1.nc", "qv").min() >= 0


@pytest.mark.parametrize("change,words", [
    (dict(zgrid=2.0), "zgrid differs"),
    (dict(clock="2026-12-07_06:00:00"), "xtime differs"),
    (dict(rim=False), "bdyMaskCell"),
])
def test_a_start_from_another_mesh_or_clock_is_refused(tmp_path, change, words):
    xs = members(tmp_path, count=2)
    a = state(tmp_path / "a.nc", **change)
    with pytest.raises(RecentreRefusal, match=words):
        recentre_files(xs, a, [tmp_path / "o0.nc", tmp_path / "o1.nc"])


def test_one_member_or_a_copied_member_is_refused(tmp_path):
    xs = members(tmp_path, count=2)
    a = state(tmp_path / "a.nc", offset=1.0)
    with pytest.raises(RecentreRefusal, match="at least two members"):
        recentre_files(xs[:1], a, [tmp_path / "o0.nc"])
    with pytest.raises(RecentreRefusal, match="same start"):
        recentre_files([xs[0], xs[0]], a, [tmp_path / "o0.nc", tmp_path / "o1.nc"])


def ensemble_run(tmp_path, count=3):
    run = tmp_path / "RUN"
    rows = []
    for i in range(count):
        key = f"m{i + 1:03d}"
        work = run / "members" / key
        (work / "init").mkdir(parents=True)
        (work / "lbc").mkdir()
        init = state(work / "init" / "init.nc", offset=i - 1.0)
        frame(work / "lbc" / "lbc.2026-12-07_00.00.00.nc", init, shift=0.25)
        frame(work / "lbc" / "lbc.2026-12-07_01.00.00.nc", init, clock="2026-12-07_01:00:00")
        first = work / "lbc" / "lbc.2026-12-07_00.00.00.nc"     # the ready marker the boundary producer writes
        first.with_name(first.name + ".ready.json").write_text(json.dumps(
            {"schema": READY, "valid_time": START, "path": first.name, "bytes": first.stat().st_size,
             "sha256": hashlib.sha256(first.read_bytes()).hexdigest()}))
        # outcome "missing" is what regional_ensemble.Record writes for every member until its forecast ran: the
        # recentre stage sits before the forecasts, so a prepared member is one the "missing" list does not name.
        rows.append({"key": key, "row": "rrfs-ens", "member": i + 1, "work_dir": str(work),
                     "init": str(work / "init" / "init.nc"), "lbc_dir": str(work / "lbc"), "outcome": "missing"})
    rows.append({"key": "m009", "outcome": "missing", "init": str(run / "nowhere.nc")})
    (run / "ensemble.json").write_text(json.dumps({"schema": "gpuwm-hex.regional-ensemble/v1", "members": rows,
                                                   "missing": [{"key": "m009", "stage": "init", "reason": "test"}]}))
    return run, rows[:count]


def test_an_ensemble_is_recentred_in_place_with_receipts_and_reruns_from_its_own_starts(tmp_path):
    run, rows = ensemble_run(tmp_path)
    originals = {row["key"]: read(row["init"], "theta") for row in rows}
    later = {row["key"]: read(Path(row["lbc_dir"]) / "lbc.2026-12-07_01.00.00.nc", "lbc_theta") for row in rows}
    a = state(tmp_path / "a.nc", offset=5.0)
    summary = recentre_ensemble(run, a, note=lambda line: None)
    assert [m["key"] for m in summary["members"]] == ["m001", "m002", "m003"]       # the missing member is left out
    for row in rows:
        work = Path(row["work_dir"])
        receipt = json.loads((work / "recentre" / "recentre-receipt.json").read_text())
        assert receipt["init_sha256_after"] != receipt["init_sha256_before"]
        assert np.array_equal(read(work / "recentre" / "before" / "init.nc", "theta"), originals[row["key"]])
        assert receipt["boundary_frame"]["fields"]
        assert receipt["boundary_frame"]["recentred"] == str(Path(row["lbc_dir"]) / "lbc.2026-12-07_00.00.00.nc")
        first = Path(row["lbc_dir"]) / "lbc.2026-12-07_00.00.00.nc"
        marker = first.with_name(first.name + ".ready.json")
        assert receipt["boundary_frame"]["ready_marker"] == str(marker)
        # the forecast's own admission of the recentred frame (it refused the old marker on the real case)
        assert checked_marker(marker, schema=READY, valid_time=START).resolve() == first.resolve()
        assert np.array_equal(read(Path(row["lbc_dir"]) / "lbc.2026-12-07_01.00.00.nc", "lbc_theta"),
                              later[row["key"]])                                    # later frames are untouched
    first = {row["key"]: read(row["init"], "theta") for row in rows}
    stale = Path(rows[0]["lbc_dir"]) / "lbc.2026-12-07_00.00.00.nc.ready.json"     # as a run before the reseal left it
    stale.write_text(json.dumps({**json.loads(stale.read_text()), "sha256": "0" * 64}))
    assert recentre_ensemble(run, a, note=lambda line: None)["reused"]
    assert checked_marker(stale, schema=READY, valid_time=START)                     # resealed on reuse
    b = state(tmp_path / "b.nc", offset=-3.0)
    recentre_ensemble(run, b, note=lambda line: None)                               # from the kept own starts
    direct = [tmp_path / f"d{i}.nc" for i in range(3)]
    recentre_files([Path(r["work_dir"]) / "recentre" / "before" / "init.nc" for r in rows], b, direct)
    for row, path in zip(rows, direct):
        assert np.array_equal(read(row["init"], "theta"), read(path, "theta"))
        assert not np.array_equal(read(row["init"], "theta"), first[row["key"]])


def test_shared_boundary_folders_are_refused(tmp_path):
    run, rows = ensemble_run(tmp_path, count=2)
    record = json.loads((run / "ensemble.json").read_text())
    record["members"][1]["lbc_dir"] = record["members"][0]["lbc_dir"]
    (run / "ensemble.json").write_text(json.dumps(record))
    with pytest.raises(RecentreRefusal, match="share the boundary folder"):
        recentre_ensemble(run, state(tmp_path / "a.nc"), note=lambda line: None)


def test_regional_options_are_off_by_default_and_refused_alone(tmp_path):
    from woof.hex.cli import build_parser
    base = ["regional", "--point", "41.5,-75.0", "--work-dir", str(tmp_path / "w")]
    args = build_parser("regional").parse_args(base)
    assert args.recenter_on is None and args.recenter_humidity is None
    check_arguments(args)                                                            # off: nothing to say
    args = build_parser("regional").parse_args(base + ["--recenter-humidity", "specific"])
    with pytest.raises(RecentreRefusal, match="without --recenter-on nothing is recentred"):
        check_arguments(args)
    a = state(tmp_path / "a.nc")
    args = build_parser("regional").parse_args(base + ["--recenter-on", str(a)])
    with pytest.raises(RecentreRefusal, match="give --members"):
        check_arguments(args)
    args.members = "all"
    check_arguments(args, start_time=START)
    with pytest.raises(RecentreRefusal, match="this run starts at"):
        check_arguments(args, start_time="2026-12-07_06:00:00")
    args.recenter_on = tmp_path / "missing.nc"
    with pytest.raises(RecentreRefusal, match="no such file"):
        check_arguments(args)


def test_the_door_with_no_card_stops_in_one_line(tmp_path):
    run, _ = ensemble_run(tmp_path, count=2)
    a = state(tmp_path / "a.nc", offset=1.0)
    env = {**os.environ, "GPUWM_NO_LOCAL_GPU": "1"}
    done = subprocess.run([sys.executable, "-m", "woof.hex", "recentre", "--analysis", str(a), "--ensemble", str(run)],
                          capture_output=True, text=True, env=env)
    assert done.returncode == 2
    assert done.stdout.strip().splitlines()[-1].startswith("woof hex recentre: recentre runs on the GPU")
    assert not (run / "members" / "m001" / "recentre").exists()                    # no member file touched


def test_every_table_row_names_a_known_kind():
    assert set(FIELD_KINDS.values()) <= {"additive", "positive", "fraction", "water", "count"}
    assert issubclass(RecentreRefusal, EnsembleRefusal)


def test_the_region_ensemble_runs_recentre_between_boundaries_and_forecasts_only_when_asked(tmp_path, monkeypatch):
    import argparse
    from woof.hex import cli, regional_ensemble
    from woof.hex.regional_ensemble import RegionalEnsembleRefusal, selected_stages
    asked = argparse.Namespace(stage="all", skip=[], no_products=False, recenter_on=tmp_path / "a.nc",
                               recenter_humidity=None)
    stages = selected_stages(asked)
    assert stages.index("lbc") < stages.index("recentre") < stages.index("forecast")
    assert "recentre" not in selected_stages(argparse.Namespace(stage="all", skip=[], no_products=False,
                                                                recenter_on=None, recenter_humidity=None))

    class Record:
        run = tmp_path / "RUN"
        def save(self):
            pass

    class Status:
        def note(self, text):
            pass

    seen = []
    monkeypatch.setattr(cli, "run_stage", lambda argv, env=None: seen.append(list(argv)) or 0)
    result = regional_ensemble._stage_recentre(asked, Record(), Status(), {})
    assert seen[0][:1] == ["recentre"] and seen[0][-2:] == ["--recenter-humidity", "relative"]
    assert result["receipt"].endswith("recentre-receipt.json")
    monkeypatch.setattr(cli, "run_stage", lambda argv, env=None: 2)
    with pytest.raises(RegionalEnsembleRefusal, match="no member runs unrecentred"):
        regional_ensemble._stage_recentre(asked, Record(), Status(), {})


def test_the_region_ensemble_stages_can_be_named_on_the_command_line_and_a_single_region_refuses_them(tmp_path):
    # Measured on the real case: `regional --members 1-3 --recenter-on A --skip recentre` stopped in the parser
    # ("invalid choice: 'recentre'"), so the stage could be neither run alone nor left out of a preparation.
    from woof.hex.cli import build_parser
    from woof.hex.regional_door import RegionalRefusal, run_regional
    from woof.hex.regional_ensemble import selected_stages
    base = ["regional", "--point", "41.5,-75.0", "--work-dir", str(tmp_path / "w")]
    for words in (["--stage", "recentre"], ["--skip", "recentre"], ["--stage", "ensemble-products"]):
        build_parser("regional").parse_args(base + words)
    args = build_parser("regional").parse_args(base + ["--members", "1-3", "--recenter-on", str(tmp_path / "a.nc"),
                                                       "--skip", "recentre", "--skip", "forecast",
                                                       "--skip", "products"])
    assert selected_stages(args) == ["mesh", "intermediate", "init", "lbc"]
    args = build_parser("regional").parse_args(base + ["--stage", "recentre"])
    with pytest.raises(RegionalRefusal, match="runs only with --members"):
        run_regional(args)
    assert not (tmp_path / "w").exists()


def test_the_recentre_stage_alone_without_an_analysis_is_refused_in_one_line_before_any_file(tmp_path):
    # Measured: `regional --members 1-3 --stage recentre` with no --recenter-on
    # wrote RUN/ensemble.json and then died on a TypeError traceback.
    from woof.hex.cli import build_parser
    from woof.hex.regional_ensemble import RegionalEnsembleRefusal, selected_stages
    base = ["regional", "--point", "41.5,-75.0", "--work-dir", str(tmp_path / "w"), "--members", "1-3"]
    args = build_parser("regional").parse_args(base + ["--stage", "recentre"])
    with pytest.raises(RegionalEnsembleRefusal, match="give --recenter-on"):
        selected_stages(args)
    args = build_parser("regional").parse_args(base + ["--stage", "recentre", "--recenter-on", str(tmp_path / "a.nc")])
    assert selected_stages(args) == ["recentre"]


def test_a_recentred_member_is_named_as_recentred_and_only_while_its_start_is_the_recentred_one(tmp_path):
    # Measured on the real case: the recentred members' forecasts named their start
    # "RRFS v1 ensemble member (REFS) ... 2026-12-07T00" with no word of the recentre.
    from woof.hex.recentre import recentred_on, sha256
    run, rows = ensemble_run(tmp_path, count=2)
    a = state(tmp_path / "a.nc", offset=5.0)
    assert recentred_on(rows[0]) is None                                            # never recentred
    recentre_ensemble(run, a, note=lambda line: None)
    words = recentred_on(rows[0], sha256(a))
    assert words == f"a.nc (sha256 {sha256(a)[:12]})" and recentred_on(rows[0]) == words
    assert recentred_on(rows[0], "0" * 64) is None                                  # a recentre on another analysis
    state(Path(rows[1]["init"]), offset=7.0)                                        # the door rebuilt this start
    assert recentred_on(rows[1]) is None


def test_the_ensemble_and_recentre_sources_name_no_numbered_host():
    # Measured: device_admission.py carried a lab host by its number in a row's
    # receipt words, and those words ship in the public package. The pattern is assembled so this file passes its own
    # scan.
    import re
    tree = Path(__file__).resolve().parents[1]
    host = re.compile(r"\b" + "no" + r"de-[0-9]\b")
    names = ["recentre.py", "regional_ensemble.py", "member_spec.py", "device_admission.py", "ensemble_products.py",
             "packaged_intermediate.py", "regional_door.py", "global_ensemble.py", "ensemble.py"]
    found = [f"{name}:{number}" for name in names
             for number, line in enumerate((tree / "src" / "hexcore" / name).read_text(encoding="utf-8").splitlines(), 1)
             if host.search(line)]
    found += [f"{doc.name}:{number}" for doc in sorted((tree / "docs").glob("re*.md"))
              for number, line in enumerate(doc.read_text(encoding="utf-8").splitlines(), 1) if host.search(line)]
    assert not found, found


def test_a_refused_ensemble_recentre_leaves_no_partial_files_and_the_starts_as_they_were(tmp_path):
    # Measured on the real case: --recenter-humidity specific refused (qv below zero)
    # and left an analysis-sized init.partial.nc in every member's recentre folder.
    run, rows = ensemble_run(tmp_path)
    before = {row["key"]: hashlib.sha256(Path(row["init"]).read_bytes()).hexdigest() for row in rows}
    a = state(tmp_path / "a.nc", offset=0.0, qv=0.0002)        # member spread 1e-3 about a 2e-4 centre
    with pytest.raises(RecentreRefusal, match="below zero"):
        recentre_ensemble(run, a, humidity="specific", note=lambda line: None)
    assert sorted(p.name for p in run.rglob("*partial*")) == []
    assert {row["key"]: hashlib.sha256(Path(row["init"]).read_bytes()).hexdigest() for row in rows} == before


def _rain(path, qr, w=0.0, *, nr=None, snow=0.0):
    """A small start whose cells hold the rain (g/kg), updraft (m/s) and snow on the ground asked for."""
    state(path, offset=0.0, rim=False)
    with Dataset(path, "r+") as ds:
        cell3 = ("Time", "nCells", "nVertLevels")
        ds.createVariable("qr", "f4", cell3)[0] = np.asarray(qr, dtype=float).reshape(-1, 1) * np.ones(LEVELS) * 1e-3
        ds.createVariable("nr", "f4", cell3)[0] = np.asarray(qr if nr is None else nr,
                                                             dtype=float).reshape(-1, 1) * np.ones(LEVELS) * 1e3
        ds.createVariable("snow", "f4", ("Time", "nCells"))[0] = np.asarray(qr, dtype=float) + snow
        ds["w"][0] = np.asarray(w, dtype=float).reshape(-1, 1) * np.ones(LEVELS + 1)
    return Path(path)


def test_the_analysis_rain_is_not_piled_into_the_one_member_that_had_some(tmp_path):
    # THE BREAKAGE: 2 g/kg in the analysis and rain in one member of eight gave that member 16 and the others none, a
    # trace of 1e-9 g/kg included. By hand: 2 x (x + 2) / (mean + 2).
    cases = [  # analysis, the eight members, what each then has
        (2.0, [3, 0, 0, 0, 0, 0, 0, 0], [2 * 5 / 2.375] + [2 * 2 / 2.375] * 7),
        (2.0, [1e-9, 0, 0, 0, 0, 0, 0, 0], [2.0] * 8),
        (2.0, [0] * 8, [2.0] * 8),
        (2.0, [3, 3, 3, 3, 0, 0, 0, 0], [2 * 5 / 3.5] * 4 + [2 * 2 / 3.5] * 4),
        (0.0, [3, 3, 3, 3, 3, 3, 3, 0], [0.0] * 8)]
    column = lambda pick: [pick(case) for case in cases] + [0.0] * (CELLS - len(cases))  # noqa: E731
    analysis = _rain(tmp_path / "a.nc", column(lambda case: case[0]))
    xs = [_rain(tmp_path / f"x{i}.nc", column(lambda case: case[1][i])) for i in range(8)]
    out = [tmp_path / f"o{i}.nc" for i in range(8)]
    recentre_files(xs, analysis, out, humidity="relative")
    for name, unit in (("qr", 1e3), ("nr", 1e-3), ("snow", 1.0)):
        got = np.stack([read(p, name).reshape(CELLS, -1)[:, 0] for p in out], axis=1) * unit
        for number, case in enumerate(cases):
            assert np.allclose(got[number], case[2], rtol=1e-5), (name, number)
            assert got[number].mean() == pytest.approx(case[0], rel=1e-5)


def test_two_storms_at_one_place_do_not_add_their_updrafts(tmp_path):
    # THE BREAKAGE (Florida, 20 Aug 2026): 25 m/s in the analysis and 30 in a member became 48.
    quiet = [0.3, -0.2, 0.1, 0.0]
    analysis = _rain(tmp_path / "a.nc", [0] * CELLS, w=[25.0, -12.0, 0.4, 0.0, 0, 0, 0, 0])
    xs = [_rain(tmp_path / f"x{i}.nc", [0] * CELLS,
                w=[30.0 if i == 0 else 0.0, -15.0 if i == 0 else 0.0, quiet[i], quiet[i], 0, 0, 0, 0]) for i in range(4)]
    out = [tmp_path / f"o{i}.nc" for i in range(4)]
    recentre_files(xs, analysis, out)
    w = np.stack([read(p, "w")[0, :, 0] for p in out])
    assert np.allclose(w.mean(axis=0)[:4], [25.0, -12.0, 0.4, 0.0], atol=1e-5)     # the mean is still the analysis
    assert w[:, 0].max() <= 31.0 + 1e-4 and w[:, 1].min() >= -16.0 - 1e-4 and w[0, 0] > w[1, 0]
    # Quiet air is moved as before, to the last bit.
    mean = np.mean([np.float64(np.float32(v)) for v in quiet])
    assert np.array_equal(w[:, 2].astype("f4"), [np.float32(np.float64(np.float32(0.4)) + np.float64(np.float32(v)) - mean)
                                                 for v in quiet])


def test_an_edge_file_takes_the_amount_of_rain_the_start_took_not_its_factor(tmp_path):
    # THE BREAKAGE: 1e-9 kg/kg in the start and 0.01 g/kg in an edge file of another model gave 10 kg of rain per kg.
    xs = [_rain(tmp_path / f"x{i}.nc", [1e-6] * CELLS) for i in range(2)]
    with Dataset(xs[1], "r+") as ds:
        ds["theta"][:] = ds["theta"][:] + 1.0
    analysis = _rain(tmp_path / "a.nc", [1.0] * CELLS)
    frames = []
    for i, x in enumerate(xs):
        frames.append(frame(tmp_path / f"lbc{i}.nc", x))
        with Dataset(frames[-1], "r+") as ds:
            ds.createVariable("lbc_qr", "f4", ("Time", "nCells", "nVertLevels"))[:] = 1e-5
    out, fout = [tmp_path / f"o{i}.nc" for i in range(2)], [tmp_path / f"f{i}.nc" for i in range(2)]
    recentre_files(xs, analysis, out, lbc_frames=list(zip(frames, fout)))
    assert np.allclose(read(fout[0], "lbc_qr"), 1e-5 + 1e-3, rtol=1e-4)
