"""``woof bench report`` reads a finished run's own files and prints the benchmark statistics.

CPU tier.  The run folders here are written by the test in the shape a ``woof go --outdir`` leaves
(``chain/run/progress.jsonl``, ``chain/run/report.json``, the captured go output in ``run.log``); the arithmetic
is held against the benchmark campaign's own parser, transcribed below unchanged in method.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from woof import bench_report
from woof.cli import build_parser, main


def _campaign_hr2(progress: Path, dt: float) -> float:
    """The campaign parser's hour-2 statistic (metrics.py: middle step record to the last, per forecast hour)."""
    recs = [json.loads(line) for line in progress.read_text().splitlines() if line.strip()]
    steps = sorted((r for r in recs if "step" in r and "emitted_unix_ms" in r), key=lambda r: r["step"])
    spf = 3600.0 / dt
    a, z = steps[len(steps) // 2], steps[-1]
    return round((z["emitted_unix_ms"] - a["emitted_unix_ms"]) / 1000 / ((z["step"] - a["step"]) / spf), 3)


def _write_run(root: Path, *, hours: int = 2, dt: float = 15.0, seed: int = 7, devices: dict | None = None,
               log: bool = True, extra_domain: bool = False) -> Path:
    rng = random.Random(seed)
    run = root / "run"
    fc = run / "chain" / "run"
    fc.mkdir(parents=True)
    t = 1796756155919
    lines = [{"schema": "gpuwm.step-log/v3", "event": "run_start", "emitted_unix_ms": t}]
    t += 9000
    nsteps = int(hours * 3600 / dt)
    for step in range(1, nsteps + 1):
        t += (1100 if step == 1 else 0) + rng.randint(20, 40)
        lines.append({"schema": "gpuwm.step-log/v3", "event": "step", "domain": 1, "step": step,
                      "emitted_unix_ms": t, "model_seconds": step * dt})
        if extra_domain:
            lines.append({"event": "step", "domain": 2, "step": step * 3, "emitted_unix_ms": t + 5,
                          "model_seconds": step * dt})
        if step % int(3600 / dt) == 0:
            lines.append({"event": "output_written", "emitted_unix_ms": t + 300})
            t += 300
    lines.append({"event": "domain_end", "domain": 1, "steps": nsteps, "emitted_unix_ms": t})
    lines.append({"event": "run_end", "steps": nsteps, "emitted_unix_ms": t})
    (fc / "progress.jsonl").write_text("\n".join(json.dumps(r) for r in lines) + "\n")
    report = {"domain": {"dt_seconds": dt, "dx_m": 3000.0, "dy_m": 3000.0, "grid_id": 1,
                         "nx": 200, "ny": 160, "nz": 49},
              "timing_seconds": {"forecast_and_io_inclusive": 16.50405379384756},
              "wall_seconds": 25.499924862757325, "run_seconds": hours * 3600.0, "status": "PASS",
              "numerics": {"mode": "fast"}, "gpuwm_version": "3.0.14",
              "host_threads": {"free_threaded_build": False},
              "provenance": {"executing_version": "3.0.14", "install_kind": "wheel", "versions_agree": True}}
    if devices is not None:
        report["devices"] = {"options": devices}
    (fc / "report.json").write_text(json.dumps(report))
    # A prepared bundle's own receipts sit beside the run and are never read.
    (run / "prepared").mkdir()
    (run / "prepared" / "progress.jsonl").write_text(json.dumps({"step": 1, "emitted_unix_ms": 1}) + "\n")
    if log:
        (root / "run" / "run.log").write_text(
            "go: forecast (0m 19s)\ngo: complete. Output: x\ngo: launch to done 0m 36s; per-stage timings in e\n")
    return run


def test_second_half_agrees_with_the_campaign_parser(tmp_path):
    for seed in range(5):
        run = _write_run(tmp_path / str(seed), seed=seed)
        result = bench_report.report(run)
        assert result["statistic"] == "second-half"
        assert result["s_per_fh"] == _campaign_hr2(run / "chain" / "run" / "progress.jsonl", 15.0)
        assert result["step_range"] == [241, 480]
        # A native path: backslashes on Windows (public ci 48251380541 compared it with a "/" suffix).
        assert Path(result["inputs"]["progress"]).parts[-3:] == ("chain", "run", "progress.jsonl")


def test_run_facts_come_from_the_run(tmp_path):
    result = bench_report.report(_write_run(tmp_path))
    run = result["run"]
    assert run["grid"] == {"nx": 200, "ny": 160, "nz": 49}
    assert run["dt_s"] == 15.0 and run["steps"] == 480
    assert run["cards"] == 1
    assert run["forecast_and_io_s"] == 16.504
    assert run["version"] == "3.0.14"
    assert run["numerics"] == "fast"
    assert run["launch_to_done"]["seconds"] == 36


def test_cards_from_the_devices_receipt(tmp_path):
    run = _write_run(tmp_path, devices={"count": 4, "grid": "4x1", "ids": [0, 1, 2, 3], "transport": "peer"})
    facts = bench_report.report(run)["run"]
    assert facts["cards"] == 4 and facts["card_grid"] == "4x1"


def test_hour_window_is_the_mean_of_the_hourly_walls(tmp_path):
    run = _write_run(tmp_path, hours=6)
    result = bench_report.report(run, hours=(2, 6))
    walls = [row["wall_s"] for row in result["per_hour"]]
    assert [row["hour"] for row in result["per_hour"]] == [2, 3, 4, 5, 6]
    assert abs(result["s_per_fh"] - sum(walls) / len(walls)) < 1e-3
    assert result["step_range"] == [240, 1440]


def test_nest_step_records_are_not_the_root(tmp_path):
    plain = bench_report.report(_write_run(tmp_path / "a", seed=3))
    nested = bench_report.report(_write_run(tmp_path / "b", seed=3, extra_domain=True))
    assert nested["s_per_fh"] == plain["s_per_fh"]


def test_refusals_name_what_is_missing(tmp_path):
    with pytest.raises(bench_report.BenchRefusal, match="no progress.jsonl"):
        bench_report.report(tmp_path)
    run = _write_run(tmp_path / "r")
    with pytest.raises(bench_report.BenchRefusal, match="end at forecast hour 2"):
        bench_report.report(run, hours=(2, 48))


def test_launch_to_done_not_recorded_is_said(tmp_path, capsys):
    run = _write_run(tmp_path, log=False)
    assert main(["bench", "report", str(run)]) == 0
    out = capsys.readouterr().out
    assert "launch to done: not recorded in the run" in out


def test_go_writes_launch_to_done_into_the_run(tmp_path):
    """`woof go` appends its closing timing lines to the run's launch.log, where the report reads them."""
    import woof
    from woof.go_cli import record_closing_lines, registered_closing_lines

    run = _write_run(tmp_path, log=False)
    (run / "launch.log").write_text("prepared forecast: stage output\n")
    _, after = registered_closing_lines({}, first_plot_unix_ms=None, done_unix_ms=woof.LAUNCH_UNIX_MS + 95_400,
                                        events_path=run / "events.jsonl")
    record_closing_lines(run / "launch.log", after)
    record_closing_lines(run / "launch.log", [])
    text = (run / "launch.log").read_text()
    assert text.startswith("prepared forecast: stage output\n") and text.endswith("\n")
    assert bench_report.report(run)["run"]["launch_to_done"]["seconds"] == 95
    record_closing_lines(run / "missing-folder" / "launch.log", after)  # an unwritable log is not an error


def test_the_door(tmp_path, capsys):
    run = _write_run(tmp_path)
    args = build_parser().parse_args(["bench", "report", str(run), "--hours", "2-2", "--json"])
    assert args.hours == (2, 2) and args.json
    assert main(["bench", "report", str(run)]) == 0
    out = capsys.readouterr().out
    expected = _campaign_hr2(run / "chain" / "run" / "progress.jsonl", 15.0)
    assert out.splitlines()[0].startswith(f"{expected:.3f} s per forecast hour (second-half")
    assert "grid: 200 x 160 x 49 at 3 km" in out and "woof: 3.0.14 (wheel)" in out
    assert main(["bench", "report", str(tmp_path / "missing")]) == 2
    with pytest.raises(SystemExit):
        build_parser().parse_args(["bench", "report", str(run), "--hours", "5-2"])
