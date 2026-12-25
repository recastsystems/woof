"""``woof fire-danger RUN``: a finished forecast's folder in, indices, maps and a state the next forecast goes on from.

Fire danger was a Python module that took a hand-written request and prepared hourly files; no command read a forecast.
"""
from __future__ import annotations

import json
import subprocess
import os
import sys
import types
from pathlib import Path

import pytest

netCDF4 = pytest.importorskip("netCDF4")

from woof import cli, fire_danger, fire_danger_state

#: What rw_fire_indices leaves for each of its two requests, without the weather.
NATIVE = '''
import json, sys
from pathlib import Path
with open(%(calls)r, "a") as log:
    log.write(json.dumps(sys.argv[1:]) + chr(10))
request = json.loads(Path(sys.argv[-1]).read_text())
for name in ("output", "receipt"):
    if Path(request[name]).exists():
        sys.exit("fire indices: preserving existing " + request[name])
Path(request["output"]).write_bytes(b"nc")
if sys.argv[1] == "forcing":
    if len(request["frames"]) < 3:
        sys.exit("fire indices: the forecast ends before standard noon")
    held = json.loads(Path(request["state_in"]).read_text()) if "state_in" in request else {}
    Path(request["annual_rain_output"]).write_bytes(b"nc")
    out = {"frames": len(request["frames"]), "first_frame": "a", "last_frame": "b", "nx": 3, "ny": 2, "spacing_degrees": 0.1,
           "filled_hours": 0 if held else 17, "utc_offset_hours": -7, "annual_rain_source": "normals",
           "member": held.get("member"), "nfdrs": held.get("nfdrs")}
else:
    Path(request["state_out"]).write_text(json.dumps({"member": request["member"], "nfdrs": request.get("nfdrs", "Y")}))
    out = {"products": ["kbdi", "fwi_fwi"], "daily": [{"local_date": "2026-06-20", "valid": "2026-06-20T19:00:00Z"}]}
Path(request["receipt"]).write_text(json.dumps(out))
'''


@pytest.fixture
def native(tmp_path, monkeypatch):
    calls = tmp_path / "calls"
    script = tmp_path / "rw_fire_indices"
    script.write_text(f"#!{sys.executable}\n" + NATIVE % {"calls": str(calls)}, encoding="utf-8")
    script.chmod(0o755)
    monkeypatch.setattr(fire_danger_state, "binary", lambda: script)
    drawn = []
    monkeypatch.setattr(fire_danger_state, "draw", lambda receipt, output, *, quiet: drawn.append(output))

    class Native:
        maps = drawn

        @staticmethod
        def asked():
            rows = [json.loads(line) for line in calls.read_text().splitlines()] if calls.is_file() else []
            return [(row[0] if len(row) == 2 else "run", json.loads(Path(row[-1]).read_text())) for row in rows]

    return Native()


def forecast(root: Path, *, hours=4, moving=(3,)) -> Path:
    """A run folder: domain 1 at 9 km, 2 at 3 km, 3 at 1 km following a storm."""
    folder = root / "run" / "wrfout"
    folder.mkdir(parents=True)
    for domain, dx in ((1, 9000.0), (2, 3000.0), (3, 1000.0)):
        for hour in range(hours):
            with netCDF4.Dataset(folder / f"wrfout_d{domain:02d}_2026-06-20_{hour:02d}:00:00", "w") as frame:
                frame.DX = dx
                for name, size in (("Time", None), ("south_north", 2), ("west_east", 2)):
                    frame.createDimension(name, size)
                for name in ("XLAT", "XLONG"):
                    shift = 0.1 * hour if domain in moving else 0.0
                    frame.createVariable(name, "f4", ("Time", "south_north", "west_east"))[0] = 40.0 + shift
    return folder.parent


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in program is a script")
def test_a_forecast_folder_becomes_indices_maps_and_a_state_the_next_one_goes_on_from(native, tmp_path, capsys):
    run = forecast(tmp_path)
    assert cli.main(["fire-danger", str(run)]) in (0, None)
    folder = run / "fire-danger" / "d02"  # the finest that stays in place: domain 3 follows a storm
    (forcing, first), (second, request) = native.asked()
    assert (forcing, second) == ("forcing", "run")
    assert [Path(name).name for name in first["frames"]] == [f"wrfout_d02_2026-06-20_{h:02d}:00:00" for h in range(4)]
    assert "state_in" not in first and "utc_offset_hours" not in first
    assert request["inputs"] == [str(folder / "forcing.nc")] and request["annual_rain_grid"] == str(folder / "annual-rain.nc")
    assert (request["member"], request["utc_offset_hours"], request["initial_kbdi"]) == ("d02", -7, 0.0)
    assert request["normal_rain_history"] is True
    assert native.maps == [folder / "indices.nc"]
    assert (folder / "state.json").is_file() and not (folder / "forcing.nc").exists()
    said = capsys.readouterr().out
    assert "2 maps in" in said and "start-of-season values" in said and f"--state {folder / 'state.json'}" in said

    # The same command again keeps the numbers and draws the maps; another setting does not write over them.
    assert cli.main(["fire-danger", str(run)]) in (0, None)
    assert len(native.asked()) == 2 and len(native.maps) == 2
    with pytest.raises(SystemExit, match="different request; give another --out"):
        cli.main(["fire-danger", str(run), "--initial-kbdi", "300"])

    # The next forecast goes on from the folder, under the state's own name and settings.
    later = tmp_path / "later"
    assert cli.main(["fire-danger", str(run), "--domain", "1", "--state", str(folder), "--out", str(later), "--no-maps"]) in (0, None)
    (_, forcing), (_, request) = native.asked()[2:]
    assert forcing["state_in"] == request["state_in"] == str(folder / "state.json")
    assert (request["member"], request["nfdrs"]) == ("d02", "Y") and not {"initial_kbdi", "normal_rain_history"} & set(request)
    assert len(native.maps) == 2


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in program is a script")
def test_the_folder_gpuwm_go_wrote_is_read(native, tmp_path):
    forecast(tmp_path)  # `woof go` keeps the forecast in RUN/run and names RUN to the user
    (tmp_path / "prepared").mkdir()
    assert cli.main(["fire-danger", str(tmp_path)]) in (0, None)
    assert (tmp_path / "fire-danger" / "d02" / "state.json").is_file()
    assert [Path(name).parent for name in native.asked()[0][1]["frames"]] == [tmp_path / "run" / "wrfout"] * 4


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in program is a script")
def test_a_forecast_that_ended_too_soon_is_named_and_the_folder_is_used_again(native, tmp_path):
    run = forecast(tmp_path, hours=2)
    with pytest.raises(SystemExit, match="^woof fire-danger: the forecast ends before standard noon$"):
        cli.main(["fire-danger", str(run), "--domain", "1"])
    for hour in (2, 3):
        source = run / "wrfout" / "wrfout_d01_2026-06-20_01:00:00"
        (run / "wrfout" / f"wrfout_d01_2026-06-20_{hour:02d}:00:00").write_bytes(source.read_bytes())
    assert cli.main(["fire-danger", str(run), "--domain", "1"]) in (0, None)


def test_what_cannot_be_read_is_named(native, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    run = forecast(tmp_path, moving=(1, 2, 3))
    for arguments, words in (([empty], "holds no wrfout files"), ([run], "moves with its storm"),
                             ([run, "--domain", "7"], r"no domain 7 \(it has 1, 2, 3\)"),
                             ([run, "--domain", "1", "--state", empty], "no fire-danger state at")):
        with pytest.raises(SystemExit, match=words):
            cli.main(["fire-danger", *map(str, arguments)])
    state = empty / "state.json"
    state.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="--initial-kbdi is for a new start"):
        cli.main(["fire-danger", str(run), "--domain", "1", "--state", str(state), "--initial-kbdi", "0"])
    assert native.asked() == []


def test_the_card_is_used_where_the_compiler_is_only_in_site_packages(tmp_path, native, monkeypatch):
    """The step compiles its kernel as it starts: it is given the folder CuPy's own compiler library is in."""
    pathfinder = types.ModuleType("cuda.pathfinder")
    pathfinder.load_nvidia_dynamic_lib = lambda name: types.SimpleNamespace(abs_path=f"/wheels/lib/lib{name}.so.13")
    monkeypatch.setitem(sys.modules, "cuda", types.ModuleType("cuda"))
    monkeypatch.setitem(sys.modules, "cuda.pathfinder", pathfinder)
    seen = []
    run = subprocess.run

    def watched(command, **options):
        seen.append(options.get("env"))
        done = run(command, **options)
        done.stderr = "Nelson uses Rust CPU Rayon: no card here\n"
        return done

    monkeypatch.setattr(fire_danger.subprocess, "run", watched)
    said = []
    fire_danger.fire_danger(forecast(tmp_path), say=said.append)
    name = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
    seen = [env for env in seen if env is not None]
    assert len(seen) == 2 and all(env[name].split(os.pathsep)[0] == str(Path("/wheels/lib")) for env in seen)
    assert any("on the processor, not the card (no card here)" in line for line in said)
