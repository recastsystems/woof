"""``woof hex bench report``: the three statistics of the paper's speed rows, read from a finished run's files.

The fixtures are cut from kept 0.7.6 release-box receipts (stage records and timeline marks unchanged, other
stages and ranks dropped):

* single-card-g60: 60 km x1.163842 exact, fast numerics, 12 h, one card, dt 360 s; the record's single-card
  statistic printed 6.14 s per forecast hour.
* regional-r1100-2c: 3 km hrrrv5 r1100 (558,999 cells, 59 levels), default, two cards, dt 18 s, 2 h; the
  record's regional statistic printed 125.83 (step compute 122.35).
* global-60-55-8c: gfs_v17 60 km L55 on eight cards (0.7.3 record run), dt 360 s, 4 h; the record's global
  statistic printed 2.00.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from woof.hex import bench_report
from woof.hex.cli import main

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "bench_report"


def _run(argv, capsys):
    code = main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_single_card_matches_the_record(capsys):
    code, out, _ = _run(["bench", "report", str(FIXTURES / "single-card-g60"), "--statistic", "single-card",
                         "--dt", "360", "--json"], capsys)
    assert code == 0
    result = json.loads(out)
    assert result["s_per_fh"] == 6.14
    assert result["statistic"] == "single-card"
    assert result["step_range"] == [6, 120]
    assert result["inputs"]["dt_s"] == 360.0


def test_regional_matches_the_record(capsys):
    code, out, _ = _run(["bench", "report", str(FIXTURES / "regional-r1100-2c"), "--json"], capsys)
    assert code == 0
    result = json.loads(out)
    assert result["statistic"] == "regional"
    assert result["s_per_fh"] == 125.83
    assert result["step_compute_s_per_fh"] == 122.35
    assert result["step_range"] == [201, 400]
    assert result["inputs"]["dt_s"] == 18.0
    assert result["inputs"]["cells"] == 558999
    assert result["inputs"]["levels"] == 59
    assert result["inputs"]["suite"] == "hrrrv5"


def test_global_matches_the_record(capsys):
    code, out, _ = _run(["bench", "report", str(FIXTURES / "global-60-55-8c"), "--json"], capsys)
    assert code == 0
    result = json.loads(out)
    assert result["statistic"] == "global"
    assert result["s_per_fh"] == 2.0
    assert result["step_range"] == [10, 40]
    assert result["inputs"]["cards"] == 2  # the fixture keeps ranks 0 and 1 of the eight
    assert result["inputs"]["hours"] == 4
    assert result["inputs"]["cells"] == 163842
    assert result["inputs"]["suite"] == "gfs_v17"


def test_text_form_names_its_inputs(capsys):
    code, out, _ = _run(["bench", "report", str(FIXTURES / "regional-r1100-2c")], capsys)
    assert code == 0
    assert out.startswith("125.83 s per forecast hour (regional: wall, hour 1 to 2 incl. history write)")
    for word in ("file:", "dt: 18.0", "mesh cells: 558999", "levels: 59", "suite: hrrrv5", "steps: 201 to 400",
                 "versions: not recorded in the run"):
        assert word in out


def test_regional_refuses_without_a_second_hour(tmp_path, capsys):
    run = tmp_path / "run"
    shutil.copytree(FIXTURES / "regional-r1100-2c", run)
    path = run / "forecast" / "native-runtime-timings.json"
    stages = json.loads(path.read_text())["stages"]
    keep, seen = [], 0
    for s in stages:
        seen += s["stage"] == "dycore-and-post-transport"
        if seen <= 300:
            keep.append(s)
    path.write_text(json.dumps({"stages": keep}))
    code, out, err = _run(["bench", "report", str(run)], capsys)
    assert code == 2 and out == ""
    assert "at least two whole forecast hours of steps (400 at dt 18 s); the run timed 300" in err


def test_regional_refuses_without_a_history_hour(tmp_path, capsys):
    run = tmp_path / "run"
    shutil.copytree(FIXTURES / "regional-r1100-2c", run)
    path = run / "forecast" / "native-runtime-timings.json"
    stages = [s for s in json.loads(path.read_text())["stages"] if s["stage"] != "publish-and-streams"]
    path.write_text(json.dumps({"stages": stages}))
    code, _, err = _run(["bench", "report", str(run)], capsys)
    assert code == 2
    assert "needs a history hour" in err and "publish-and-streams" in err


def test_refuses_when_the_timings_file_is_absent(tmp_path, capsys):
    (tmp_path / "regional-plan.json").write_text("{}")
    code, _, err = _run(["bench", "report", str(tmp_path), "--dt", "18"], capsys)
    assert code == 2
    assert "reads native-runtime-timings.json" in err and "has none" in err


def test_global_refuses_a_missing_mark(tmp_path, capsys):
    run = tmp_path / "run"
    shutil.copytree(FIXTURES / "global-60-55-8c", run)
    code, _, err = _run(["bench", "report", str(run), "--hours", "5"], capsys)
    assert code == 2
    assert "rank-0 mark of step 50" in err and "marks steps up to 40" in err


def test_single_card_refuses_too_few_steps(tmp_path, capsys):
    run = tmp_path / "run" / "forecast"
    run.mkdir(parents=True)
    (run / "native-runtime-timings.json").write_text(json.dumps({"stages": [
        {"stage": "dycore-and-post-transport", "wall_seconds": 1.0}, {"stage": "outer-physics", "wall_seconds": 1.0}]}))
    code, _, err = _run(["bench", "report", str(run.parent), "--statistic", "single-card", "--dt", "60"], capsys)
    assert code == 2
    assert "at least 2 steps after the first; the run timed 1" in err


def test_refuses_an_unknown_kind_and_a_missing_step(tmp_path, capsys):
    shutil.copytree(FIXTURES / "single-card-g60", tmp_path / "run")
    code, _, err = _run(["bench", "report", str(tmp_path / "run"), "--dt", "360"], capsys)
    assert code == 2 and "name the statistic with --statistic" in err
    code, _, err = _run(["bench", "report", str(tmp_path / "run"), "--statistic", "single-card"], capsys)
    assert code == 2 and "give it with --dt SECONDS" in err


def test_help_names_the_three_statistics(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["bench", "report", "--help"])
    assert stop.value.code == 0
    out = " ".join(capsys.readouterr().out.split())
    for word in ("RUN_DIR", "--statistic", "single-card", "regional", "global", "--json", "--dt", "--hours",
                 "It runs nothing and changes no forecast", "docs/benchmarks.md"):
        assert word in out


def test_no_forecast_path_imports_the_module():
    code = ("import sys; from woof.hex.cli import build_parser; build_parser('forecast'); build_parser('regional'); "
            "build_parser('global'); print('woof.hex.bench_report' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "False"
    assert bench_report.STATISTICS == ("single-card", "regional", "global")
