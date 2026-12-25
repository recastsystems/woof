"""A run's maps and soundings are in the units of its place, or as said (woof.map_units)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof import map_units, rustwx, soundings


def _frame(path: Path, grid: int, lat: float, lon: float) -> Path:
    netCDF4 = pytest.importorskip("netCDF4")
    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(path, "w") as out:
        out.GRID_ID, out.CEN_LAT, out.CEN_LON = grid, lat, lon
    return path


@pytest.fixture(autouse=True)
def _no_units(monkeypatch):
    monkeypatch.delenv(map_units.UNITS_ENV, raising=False)
    monkeypatch.delenv(map_units.UNITS_PLACE_ENV, raising=False)


@pytest.mark.parametrize("command", ["render", "go", "downscale", "run"])
def test_every_map_door_takes_units(command, capsys):
    import woof.cli as cli

    parser = cli.build_parser()
    sub = next(action for action in parser._actions
               if isinstance(action, argparse._SubParsersAction))
    door = sub.choices[command]
    option = next(action for action in door._actions if "--units" in action.option_strings)
    assert tuple(option.choices) == ("auto", "us", "metric") and option.default is None
    with pytest.raises(SystemExit) as stopped:
        door.parse_args(["--units", "celsius"])
    assert stopped.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_a_doors_units_reach_every_render_it_starts(monkeypatch):
    from woof.go_cli import render_command

    plan = {"render": Path("case/png"), "run": Path("case")}
    frames = [Path("case/wrfout/wrfout_d01_2026-01-31_18:00:00")]
    map_units.install(SimpleNamespace(units=None))
    assert not any(term.startswith("--units") for term in render_command(plan, frames))
    monkeypatch.setenv(map_units.UNITS_ENV, "us")
    map_units.install(SimpleNamespace(units="metric"))
    assert os.environ[map_units.UNITS_ENV] == "metric"
    assert "--units=metric" in render_command(plan, frames)
    map_units.install(SimpleNamespace(units="auto"))
    assert not any(term.startswith("--units") for term in render_command(plan, frames))


def test_an_environment_value_the_renderer_does_not_know_is_refused(monkeypatch, capsys):
    monkeypatch.setenv(map_units.UNITS_ENV, "celsius")
    map_units.install(SimpleNamespace(command="gui"))
    with pytest.raises(SystemExit) as stopped:
        map_units.install(SimpleNamespace(units=None, command="render"))
    assert stopped.value.code == 2
    assert "RUSTWX_UNITS='celsius' is refused" in capsys.readouterr().err


def test_a_nest_takes_its_runs_place_and_a_run_of_its_own_takes_its_own(tmp_path):
    outer = _frame(tmp_path / "wrfout_d01_2026-01-31_18_00_00", 1, 47.0, 8.0)
    nest = _frame(tmp_path / "wrfout_d02_2026-01-31_18_00_00", 2, 46.0, 9.5)
    later_life = _frame(tmp_path / "d05" / "episode-002" / "wrfout_d05_2026-01-31_18_00_00", 5, 45.0, 11.0)
    alone = _frame(tmp_path / "child" / "deep" / "er" / "wrfout_d02_2026-01-31_18_00_00", 2, 46.0, 9.5)
    assert map_units.run_place([outer]) == "47.0000,8.0000"
    assert map_units.run_place([nest]) == map_units.run_place([outer]) == map_units.run_place([later_life])
    assert map_units.run_place([alone]) == "46.0000,9.5000"
    assert map_units.run_place([tmp_path / "none", nest]) == "47.0000,8.0000"
    assert map_units.run_place([tmp_path / "none"]) is None


def test_the_renderer_is_told_the_runs_place_and_a_named_system_stands(monkeypatch, tmp_path):
    frame = _frame(tmp_path / "wrfout_d01_2026-01-31_18_00_00", 1, 47.0, 8.0)
    seen = {}

    def run(command, **kwargs):
        seen.clear()
        seen.update(kwargs["env"])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(rustwx.subprocess, "run", run)

    def draw():
        rustwx.run_renderer_series(tmp_path / "rw_wrfbatch", [frame], store_root=tmp_path / "store",
                                   out_dir=tmp_path / "run", products="2m_temperature", frames="all")

    draw()
    assert seen[map_units.UNITS_PLACE_ENV] == "47.0000,8.0000" and map_units.UNITS_ENV not in seen
    monkeypatch.setenv(map_units.UNITS_ENV, "us")
    draw()
    assert seen[map_units.UNITS_ENV] == "us" and map_units.UNITS_PLACE_ENV not in seen
    monkeypatch.delenv(map_units.UNITS_ENV)
    monkeypatch.setenv(map_units.UNITS_PLACE_ENV, "40,-100")
    draw()
    assert seen[map_units.UNITS_PLACE_ENV] == "40,-100"


def test_a_sounding_is_told_the_runs_place(monkeypatch, tmp_path):
    frame = _frame(tmp_path / "wrfout_d01_2026-01-31_18_00_00", 1, 47.0, 8.0)
    seen = {}

    class Process:
        stderr = ()

        def __init__(self, command, **kwargs):
            seen.update(kwargs.get("env") or {})

        def wait(self):
            return 0

    monkeypatch.setattr(soundings.subprocess, "Popen", Process)
    soundings._draw("rw_soundings", [{"path": str(frame), "domain": "d01", "member": "det"}],
                    [{"label": "a", "lat": 46.0, "lon": 9.0}], tmp_path, ("mean",), 60, None, 1)
    assert seen[map_units.UNITS_PLACE_ENV] == "47.0000,8.0000"
