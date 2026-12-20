"""An Earth-2 job's maps include rain: hourly, 6-hourly and the run total.

WHAT BREAKAGE THESE PIN.  `woof earth2 --model weathernext2 ... --hours 24`
(584 x 390 x 49 at 3 km, 2026-12-18) finished with rc 0 and no rain map.
The job wrote a history frame every 6 h, and it rendered each frame as its
own store, so every window (qpf_1h, qpf_6h, qpf_total) was refused with
"windowed accumulations need more than one stored whole-hour frame".  Every
Earth-2-started WOOF-ArWen run (every model row) showed no precipitation.

The job is driven here with its stages stubbed: setup records the history
interval the job asked for, the forecast writes frames at that interval, and
the render stage records what it was asked to draw and from which frames.
Nothing here runs a model, a forecast or a renderer; the run of record is in
the earth2-qpf record (a development machine, WN2 Mini, 12 h at 3 km).
"""
from __future__ import annotations

from datetime import datetime, timedelta
import json
from pathlib import Path
import subprocess

import pytest

from woof import earth2_job, render
from woof.earth2_door import build_spec

CYCLE = datetime(2026, 12, 8, 0)


def _value(command, flag):
    return command[command.index(flag) + 1]


def _drive(tmp_path, monkeypatch, hours):
    """Run one regional job through stubbed stages; the render stage's view."""

    spec = build_spec(model="weathernext2-mini", cycle="2026-12-08T00", hours=hours,
                      area=[29, -82, 35, -74])
    monkeypatch.setattr(earth2_job, "_preflight", lambda spec: None)
    from woof import earth2_fetch_cache
    monkeypatch.setattr(earth2_fetch_cache, "check_domain_coverage", lambda fetched, config: None)
    seen = {}

    def stage(name, command, root, receipt):
        command = [str(v) for v in command]
        seen.setdefault(name, command)
        if name == "setup":
            seen["interval"] = float(_value(command, "--history-interval"))
            config = Path(_value(command, "--out"))
            config.write_text('[fetch]\narea = "28,-83,36,-73"\n')
            config.with_suffix(".namelist.wps").write_text("&share\n/\n")
        elif name == "fetch-model":
            source = root / "source"
            source.mkdir()
            (source / "earth2-run.json").write_text(json.dumps(dict(
                forecast=str(source), wall_seconds=1.0, runner={})))
            (source / "prep-arguments.json").write_text(json.dumps(dict(argv=[])))
        elif name == "sim":
            # The forecast writes a frame at every multiple of the interval it was given.
            wrfout = Path(_value(command, "--outdir")) / "run-1" / "wrfout"
            wrfout.mkdir(parents=True)
            step = seen["interval"]
            for k in range(int(hours * 3600 // step) + 1):
                valid = CYCLE + timedelta(seconds=k * step)
                (wrfout / valid.strftime("wrfout_d01_%Y-%m-%d_%H_%M_%S")).write_bytes(b"")
        elif name == "render":
            if "--inputs-from" in command:
                listed = json.loads(Path(_value(command, "--inputs-from")).read_text())
                seen["frames"] = listed["wrfout"]
            else:
                seen["frames"] = [arg for arg in command if Path(arg).name.startswith("wrfout_d01_")]
        return 0

    monkeypatch.setattr(earth2_job, "_command", stage)
    earth2_job.run_job(spec, tmp_path / "job")
    return seen


@pytest.mark.parametrize("hours", [3, 12, 24])
def test_job_renders_its_rain_windows_from_every_hour(tmp_path, monkeypatch, hours):
    seen = _drive(tmp_path, monkeypatch, hours)
    render_command = seen["render"]
    # One forecast's frames as ONE timeline, the way `woof go` renders them:
    # a window is drawn between two stored hours, never inside one file.
    assert "--series" in render_command
    products = _value(render_command, "--products").split(",")
    assert {"qpf_1h", "qpf_6h", "qpf_total"} <= set(products)
    # A frame at every whole hour from the start to the end, all of them handed over.
    stamps = sorted(Path(frame).name for frame in seen["frames"])
    wanted = sorted((CYCLE + timedelta(hours=h)).strftime("wrfout_d01_%Y-%m-%d_%H_%M_%S")
                    for h in range(hours + 1))
    assert stamps == wanted


def test_storm_nest_job_writes_hourly_frames_on_both_grids(tmp_path, monkeypatch):
    spec = build_spec(model="fcn3", cycle="2024-09-24T12", hours=24, storm="auto", nest="2.5km",
                      area=[16, -95, 34, -75])
    monkeypatch.setattr(earth2_job, "_preflight", lambda spec: None)
    commands = {}

    def stage(name, command, root, receipt):
        commands[name] = [str(v) for v in command]
        if name == "fetch-model":
            (root / "source").mkdir()
            (root / "source" / "earth2-run.json").write_text(json.dumps(dict(
                forecast="forecast.nc", wall_seconds=0, runner={},
                cache_reuse=dict(wall_seconds=0, coverage=dict(search_region=dict(
                    id="forecast-area", area=[16, -95, 34, -75]))))))
        if name == "setup":
            raise RuntimeError("captured setup command")

    monkeypatch.setattr(earth2_job, "_command", stage)
    with pytest.raises(RuntimeError, match="captured setup command"):
        earth2_job.run_job(spec, tmp_path / "job")
    setup = commands["setup"]
    assert float(_value(setup, "--history-interval")) == 3600
    assert float(_value(setup, "--nest-history-interval")) == 3600


def test_per_file_render_of_several_frames_names_series(tmp_path, monkeypatch):
    """`woof render f00 f06 f12 --products qpf_6h` renders each file alone; the
    refusal says why and names `--series`, instead of only "need more than one
    stored whole-hour frame" with five frames on the command line."""

    rows = "\n".join([
        "PRODUCT\tqpf_6h\twindowed\texcluded\twindowed accumulations need more than one "
        "stored whole-hour frame\twindowed-needs-whole-hour-frames",
        "PRODUCT\t2m_temperature\tdirect\trenderable\t2m Temperature\trenderable",
        "CATALOG total=2"])

    class Result:
        returncode, stdout, stderr = 0, rows, ""

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: Result())
    path = tmp_path / "wrfout_d01_2026-12-08_06_00_00"
    available, skipped = render._available_window_request(
        Path("rw_wrfbatch"), path, "2m_temperature,qpf_6h", tmp_path, heavy=False, alone_of=5)
    assert available == "2m_temperature"
    reason = dict(skipped)["qpf_6h"]
    assert "--series" in reason and "5 files" in reason
    # One file named alone is told nothing about other files.
    _available, alone = render._available_window_request(
        Path("rw_wrfbatch"), path, "2m_temperature,qpf_6h", tmp_path, heavy=False)
    assert "--series" not in dict(alone)["qpf_6h"]
