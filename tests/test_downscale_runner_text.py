"""What ``woof downscale`` and ``woof --version`` say to an outside runner (3.0.16).

The runner session drove the first 3.0.16 candidate (E1, 1294b517d3) through
a real project: an outer domain of 150 x 150 cells writing a perimeter strip
for a 120 x 132 inner domain at ratio 3 with WPS's origin (55, 50), then the
inner domain planned at that corner.  It reported five things, each pinned
here:

1. a config derived at an explicit corner said it was derived by ``--point``;
2. ``--point`` with both starts was refused as "--point and --i-parent-start
   and --j-parent-start both place the child";
3. ``woof --version`` told a uv environment to run ``python -m pip``, which
   a uv environment does not have;
4. only size and placement had been seen named in a strip refusal: every
   field the strip check compares is refused here by name, both values
   printed, at the runner's shape and through the runner's two doors;
5. the runner detects features by five phrases in the help text; each is
   pinned literally, by the runner's own normalisation, so a rewording fails
   this file.
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timedelta
from importlib.metadata import PathDistribution
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from woof import parent_strip as ps
from woof import update_cli, version_cli
from woof.cli import main as cli_main
from woof.downscale import _derive_child_run_config, _render_child_toml
from woof.offline_child import OfflineChildPlacement
from test_downscale_cli import (
    _PARENT_CONFIG, _SURFACE_PARENT_CONFIG, _give_the_parent_a_real_projection,
    _named_checkpoint, needs_netcdf_bridge)
from test_offline_child import _history

_START = datetime(1974, 4, 3, 12)

#: The runner's project: the outer grid, the inner size, ratio and WPS origin.
_PARENT = (150, 150)
_CHILD = (120, 132)
_RATIO = 3
_ORIGIN = (55, 50)


def _placement(**changes):
    values = dict(parent_nx=_PARENT[0], parent_ny=_PARENT[1], child_nx=_CHILD[0],
                  child_ny=_CHILD[1], parent_grid_ratio=_RATIO,
                  i_parent_start=_ORIGIN[0], j_parent_start=_ORIGIN[1])
    values.update(changes)
    return OfflineChildPlacement(**values)


def _write_strip(directory, placement, *, mp=8, moist=False, nz=2, dt=12, stride=5,
                 records=11, start=_START, width=None):
    """A sealed strip from the parent's own writer: the runner's 12 s step every 5 steps.

    ``width`` defaults to what ``woof run --child-strip`` writes,
    ``max(5, 2 * ratio + 1)``: 7 columns at ratio 3, as in the runner's strip.
    """
    import numpy as np

    directory.mkdir(parents=True, exist_ok=True)
    cfg = SimpleNamespace(dt=dt, nz=nz, mp_physics=mp, use_theta_m=moist)
    if width is None:
        width = max(5, 2 * placement.parent_grid_ratio + 1)
    writer = ps._Writer(directory, cfg, placement, width, start, 0, stride)
    ny, nx = placement.parent_ny, placement.parent_nx
    for k in range(records):
        fields = {name: np.full((levels, ny + (stagger == "y"), nx + (stagger == "x")),
                                1.0 + k, "f4")
                  for name, stagger, levels, _ in writer.layout}
        writer.capture(fields, k * stride)
    writer.close(True)
    return writer.path


def _parent_frames(tmp_path, *, projection=False):
    for index in range(3):
        frame = tmp_path / f"wrfout_d01_1974-04-03_{12 + index:02d}_00_00"
        _history(frame, _START + timedelta(hours=index), ny=_PARENT[1], nx=_PARENT[0])
        if projection:
            _give_the_parent_a_real_projection(frame, ny=_PARENT[1], nx=_PARENT[0])


def _config_door(tmp_path, *, toml_lines=(), strip):
    """The runner's run step: ``--child-config`` at WPS's origin with the strip."""
    _parent_frames(tmp_path)
    namelist = tmp_path / "namelist.input"
    namelist.write_text("&physics\n mp_physics = 8,\n/\n", encoding="utf-8")
    merged = _derive_child_run_config(
        dict(_PARENT_CONFIG, dt=12.0), parent={"nx": _PARENT[0], "ny": _PARENT[1],
                                               "dx": 1000.0, "dy": 1000.0},
        ratio=_RATIO, child_nx=_CHILD[0], child_ny=_CHILD[1], run_seconds=600.0,
        output_interval_s=300.0)
    text = _render_child_toml(merged)
    for line in toml_lines:
        key = line.split("=")[0].strip()
        kept = [row for row in text.splitlines() if row.split("=")[0].strip() != key]
        at = kept.index("[run]") + 1
        text = "\n".join(kept[:at] + [line] + kept[at:]) + "\n"
    child_toml = tmp_path / "child.toml"
    child_toml.write_text(text, encoding="utf-8")
    return [
        "downscale", str(tmp_path), "--parent-domain", "1",
        "--parent-namelist", str(namelist),
        "--child-config", str(child_toml), "--ratio", str(_RATIO),
        "--i-parent-start", str(_ORIGIN[0]), "--j-parent-start", str(_ORIGIN[1]),
        "--parent-terrain", "--accept-parent-cadence", "--parent-strip", str(strip),
        "--out", str(tmp_path / "child-run"), "--dry-run"]


def _corner_door(tmp_path, *, strip=None, point=None, starts=True):
    """The runner's planning step: an explicit corner (or ``--point``), parent restart evidence.

    The checkpoint records the parent's exact step, 12 s, as a woof restart does.
    """
    import json

    import numpy as np

    _parent_frames(tmp_path, projection=True)
    restart = _named_checkpoint(
        tmp_path,
        dict(_SURFACE_PARENT_CONFIG, nx=_PARENT[0], ny=_PARENT[1], nz=2, grid_id=1,
             dt=12.0, run_seconds=7200.0, nested=False, specified=False))
    with np.load(restart) as archive:
        header = json.loads(bytes(archive["__gpuwm_restart_header__"]).decode("utf-8"))
    header.update(step_num=12, step_den=1)
    np.savez(restart, __gpuwm_restart_header__=np.frombuffer(
        json.dumps(header).encode("utf-8"), dtype=np.uint8))
    args = ["downscale", str(tmp_path), "--parent-restart", "latest",
            "--physics-profile", "parent", "--ratio", str(_RATIO),
            "--child-levels", "4,2.5", "--hours", "0.25",
            "--output-interval-seconds", "900",
            "--child-size", f"{_CHILD[0]},{_CHILD[1]}",
            "--out", str(tmp_path / "child-run"), "--dry-run"]
    if starts:
        args += ["--i-parent-start", str(_ORIGIN[0]), "--j-parent-start", str(_ORIGIN[1])]
    if point is not None:
        args += ["--point", point]
    if strip is not None:
        args += ["--parent-strip", str(strip)]
    return args


def _derived_header(tmp_path):
    """The opening comment of the config a dry run derived, and the whole text."""
    text = (tmp_path / "child-run.child.toml").read_text(encoding="utf-8")
    return text.split("\n\n", 1)[0].splitlines(), text


# ---------------------------------------------------------------------------
# 1. The derived config names the route that placed the child
# ---------------------------------------------------------------------------

@needs_netcdf_bridge
def test_a_corner_derived_config_names_the_explicit_parent_origin(tmp_path, capsys):
    """E1 wrote "# derived by `woof downscale --point`" here."""
    assert cli_main(_corner_door(tmp_path)) == 0
    assert "parent start (55, 50) as given" in capsys.readouterr().out
    header, text = _derived_header(tmp_path)
    assert header[0] == "# derived by `woof downscale` at an explicit parent origin:"
    assert header[1] == "#   --i-parent-start 55 --j-parent-start 50 --child-size 120,132 --ratio 3"
    assert "--point" not in text
    prose = " ".join(line[2:] for line in header[2:])
    assert "parent start (55, 50)." in prose
    assert "child physics: inherited from the parent (the parent's physics, as asked)" in prose
    # The config still carries no placement: the run takes it from its flags.
    import tomllib

    parsed = tomllib.loads(text)
    assert not {"i_parent_start", "j_parent_start"} & set(parsed["run"])


@needs_netcdf_bridge
def test_a_point_derived_config_names_the_point(tmp_path, capsys):
    point = "39.1,-84.3"
    assert cli_main(_corner_door(tmp_path, point=point, starts=False)) == 0
    out = capsys.readouterr().out
    header, _ = _derived_header(tmp_path)
    assert header[0] == "# derived by `woof downscale` centred on a point:"
    assert header[1] == f"#   --point {point} --child-size 120,132 --ratio 3"
    start = out.split("parent start (", 1)[1].split(")", 1)[0]
    assert f"parent start ({start})." in " ".join(line[2:] for line in header[2:])


def test_a_config_rendered_outside_the_door_names_no_route():
    merged = _derive_child_run_config(
        _PARENT_CONFIG, parent={"nx": 20, "ny": 18, "dx": 1000.0, "dy": 1000.0},
        ratio=1, child_nx=12, child_ny=10, run_seconds=600.0, output_interval_s=300.0)
    first = _render_child_toml(merged).splitlines()[0]
    assert first == "# derived by `woof downscale`: parent physics"


# ---------------------------------------------------------------------------
# 2. --point with a start: "both" has two subjects
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("starts,subject", [
    (("--i-parent-start", "55", "--j-parent-start", "50"),
     "the starts (--i-parent-start/--j-parent-start)"),
    (("--i-parent-start", "55"), "the start (--i-parent-start)"),
    (("--j-parent-start", "50"), "the start (--j-parent-start)")])
def test_point_with_starts_is_refused_in_one_plain_sentence(tmp_path, capsys, starts, subject):
    rc = cli_main(["downscale", str(tmp_path), "--point", "35.88286,-97.54251",
                   *starts, "--child-size", "120,132", "--ratio", "3",
                   "--out", str(tmp_path / "child-run"), "--dry-run"])
    err = " ".join(capsys.readouterr().err.split())
    assert rc == 2
    assert f"--point and {subject} both place the child: --point centres it on a point" in err
    assert "--i-parent-start and --j-parent-start both" not in err


# ---------------------------------------------------------------------------
# 3. The upgrade line names a tool the environment has
# ---------------------------------------------------------------------------

def _wheel_shape(tmp_path, installer):
    site = tmp_path / "site-packages"
    (site / "woof").mkdir(parents=True)
    (site / "woof" / "__init__.py").write_text("", encoding="utf-8")
    info = site / "recast_woof-3.0.16.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: recast-woof\nVersion: 3.0.16\n",
                                   encoding="utf-8")
    if installer is not None:
        (info / "INSTALLER").write_text(installer, encoding="utf-8")
    distribution = PathDistribution(info)
    return version_cli.describe_install(site / "woof", distribution), distribution


def _advice(shape):
    return [line for line in version_cli.local_report(shape)
            if line.startswith("  Installed as a wheel")]


def test_a_uv_install_is_told_to_upgrade_with_uv(tmp_path, monkeypatch):
    """uv writes "uv" into INSTALLER; its environment has no pip module."""
    monkeypatch.setattr(update_cli, "_is_windows", lambda: False)
    monkeypatch.setattr(update_cli.sys, "executable", "/srv/my env/bin/python3")
    shape, _ = _wheel_shape(tmp_path, "uv\n")
    assert shape["installer"] == "uv"
    assert _advice(shape) == [
        "  Installed as a wheel; upgrade with: "
        "uv pip install --python '/srv/my env/bin/python3' --upgrade recast-woof"]


def test_a_pip_install_with_pip_present_keeps_the_pip_line(tmp_path, monkeypatch):
    monkeypatch.setattr(update_cli, "_is_windows", lambda: False)
    monkeypatch.setattr(update_cli.sys, "executable", "/srv/venv/bin/python3")
    monkeypatch.setattr(update_cli, "_interpreter_has_pip", lambda: True)
    shape, _ = _wheel_shape(tmp_path, "pip\n")
    assert _advice(shape) == [
        "  Installed as a wheel; upgrade with: /srv/venv/bin/python3 -m pip install --upgrade recast-woof"]


@pytest.mark.parametrize("installer,has_pip", [(None, True), (None, False), ("pip", False),
                                               ("conda", True)])
def test_an_install_that_does_not_say_who_made_it_gets_both_lines(tmp_path, monkeypatch,
                                                                    installer, has_pip):
    monkeypatch.setattr(update_cli, "_is_windows", lambda: False)
    monkeypatch.setattr(update_cli.sys, "executable", "/srv/venv/bin/python3")
    monkeypatch.setattr(update_cli, "_interpreter_has_pip", lambda: has_pip)
    shape, _ = _wheel_shape(tmp_path, installer)
    line, = _advice(shape)
    assert "/srv/venv/bin/python3 -m pip install --upgrade recast-woof (pip)" in line
    assert "uv pip install --python /srv/venv/bin/python3 --upgrade recast-woof" in line


def test_the_uv_line_on_windows_quotes_the_interpreter_for_powershell(monkeypatch):
    monkeypatch.setattr(update_cli, "_is_windows", lambda: True)
    monkeypatch.setattr(update_cli.sys, "executable", r"D:\envs\O'Neil\my env\Scripts\python.exe")
    assert update_cli.upgrade_command("recast-woof", "uv") == (
        r"uv pip install --python 'D:\envs\O''Neil\my env\Scripts\python.exe' --upgrade recast-woof")
    assert update_cli.upgrade_command("recast-woof") == (
        r"& 'D:\envs\O''Neil\my env\Scripts\python.exe' -m pip install --upgrade recast-woof")


def test_update_names_uv_for_a_uv_install(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(update_cli, "_is_windows", lambda: False)
    monkeypatch.setattr(update_cli.sys, "executable", "/srv/venv/bin/python3")
    _, distribution = _wheel_shape(tmp_path, "uv")
    monkeypatch.setattr("woof.runtime_manifest.installed_distribution",
                        lambda package="woof": distribution)
    assert cli_main(["update"]) == 0
    out = capsys.readouterr().out
    assert "  upgrade: uv pip install --python /srv/venv/bin/python3 --upgrade recast-woof" in out
    assert "#   uv pip install --upgrade recast-woof" in out
    assert "-m pip" not in out


# ---------------------------------------------------------------------------
# 4. Every field the strip check compares is refused by name, both values
# ---------------------------------------------------------------------------

#: (strip writer changes, child-config lines, what the refusal must say)
_FIELDS = {
    "placement": (dict(placement=_placement(j_parent_start=51)), (),
                  "child placement differs: strip i,j start 55,51, request 55,50"),
    "child size": (dict(placement=_placement(child_nx=123, child_ny=135)), (),
                   "child size differs: strip 123x135, request 120x132"),
    "ratio": (dict(placement=_placement(parent_grid_ratio=2), width=7), (),
              "ratio differs: strip 2, request 3"),
    "parent grid": (dict(placement=_placement(parent_nx=151)), (),
                    "parent grid differs: strip 151x150, request 150x150"),
    "vertical levels": (dict(nz=3), (), "vertical levels differ: strip 3, parent history 2"),
    "microphysics": (dict(mp=28), (),
                     "microphysics differs: strip mp_physics 28, parent history 8"),
    "width": (dict(width=5), (), "width does not fit: strip 5 columns, child needs 7 to 120"),
    "child width": ({}, ("spec_bdy_width = 10",),
                    "width does not fit: strip 7 columns, child needs 10 to 120"),
    "moisture": ({}, ("use_theta_m = 1",),
                 "moisture differs: strip carries no moist theta (THM), child runs use_theta_m"),
    "child step": ({}, ("dt = 7.0",),
                   "strip interval does not span whole child steps: strip interval 60 s, "
                   "child dt 7 s"),
    "record": (dict(start=_START - timedelta(seconds=24)), (),
               "child start is between two strip records: strip records every 60 s from "
               "1974-04-03T11:59:36Z, child start 1974-04-03T12:00:00Z"),
    "late start": (dict(start=_START + timedelta(seconds=60)), (),
                   "strip starts after the child: strip records every 60 s from "
                   "1974-04-03T12:01:00Z, child start 1974-04-03T12:00:00Z"),
    "coverage": (dict(records=4), (),
                 "strip covers through 1974-04-03T12:03:00Z, child requested through "
                 "1974-04-03T12:10:00Z"),
}
_LABELS = ("parent grid differs", "ratio differs", "child size differs",
           "child placement differs", "child placement field", "vertical levels differ",
           "microphysics differs", "width does not fit", "moisture differs",
           "parent step differs", "child step differs", "whole child steps",
           "strip records every", "strip covers through")


@needs_netcdf_bridge
@pytest.mark.parametrize("field", sorted(_FIELDS))
def test_each_strip_field_is_refused_by_name_on_the_runners_run_route(tmp_path, capsys, field):
    """``--child-config`` at (55, 50), the strip a 150 x 150 parent wrote, one field off."""
    writer, lines, expected = _FIELDS[field]
    writer = dict(writer)
    placement = writer.pop("placement", _placement())
    strip = _write_strip(tmp_path / "strip", placement, **writer)
    rc = cli_main(_config_door(tmp_path, toml_lines=lines, strip=strip))
    err = " ".join(capsys.readouterr().err.split())
    assert rc == 2, err
    assert f"invalid parent strip {strip.resolve()}: {expected}" in err
    others = [label for label in _LABELS if label in err and label not in expected]
    assert others == [], (field, others)


@needs_netcdf_bridge
def test_the_matching_strip_is_taken_on_the_runners_run_route(tmp_path, capsys):
    """The control: the same door and the strip written for it."""
    import json

    from woof.downscale import downscale_plan_path

    strip = _write_strip(tmp_path / "strip", _placement())
    rc = cli_main(_config_door(tmp_path, strip=strip))
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    plan = json.loads(downscale_plan_path(tmp_path / "child-run", dry_run=True)
                      .read_text(encoding="utf-8"))
    assert Path(plan["parent_strip"]["path"]).resolve() == strip.resolve()
    assert not [label for label in _LABELS if label in captured.err]


@needs_netcdf_bridge
def test_a_strip_on_another_parent_step_is_refused_with_both_steps(tmp_path, capsys):
    """The planning route reads the parent restart's step: 12 s here, the strip's 10 s."""
    strip = _write_strip(tmp_path / "strip", _placement(), dt=10, stride=6, records=16)
    rc = cli_main(_corner_door(tmp_path, strip=strip))
    err = " ".join(capsys.readouterr().err.split())
    assert rc == 2
    assert (f"invalid parent strip {strip.resolve()}: parent step differs: strip 10 s, "
            "parent restart 12 s") in err


def test_a_placement_field_one_side_lacks_is_named_with_both_values():
    placement = _placement()
    header = dict(placement=dict(asdict(placement), parent_grid_id=2), nz=2, mp=8,
                  width=7, moist=0)
    contract = SimpleNamespace(frames=[SimpleNamespace(dimensions={"bottom_top": 2})],
                               source_mp_physics=8)
    cfg = SimpleNamespace(spec_bdy_width=5, nx=120, ny=132, use_theta_m=0)
    assert ps.strip_differences(header, placement, contract, cfg) == [
        "child placement field parent_grid_id differs: strip 2, request absent"]


def test_a_child_step_other_than_the_strips_is_named_with_both_values(tmp_path):
    strip = _write_strip(tmp_path, _placement(), records=3)
    contract = SimpleNamespace(
        frames=[SimpleNamespace(dimensions={"bottom_top": 2}, path=strip)],
        source_mp_physics=8, start_time=_START)
    cfg = SimpleNamespace(spec_bdy_width=5, nx=120, ny=132, use_theta_m=0, dt=6.0,
                          run_seconds=60.0)
    from woof.offline_child import OfflineChildContractError

    with pytest.raises(OfflineChildContractError) as caught:
        ps.select_strip(str(strip), contract, _placement(), cfg, child_step=4)
    assert "child step differs: strip child step 4 s, child dt 6 s" in str(caught.value)


# ---------------------------------------------------------------------------
# 5. The phrases the runner detects features by
# ---------------------------------------------------------------------------

#: Printed where: ``woof/downscale.py`` ``register_cli`` -- the
#: ``--i-parent-start``/``--j-parent-start`` help, the ``--parent-strip`` help,
#: the ``--edge-hold`` help and the parser epilog (from
#: ``woof.downscale_pricing.CHILD_SNAPSHOT_HELP_PHRASE``); and
#: ``woof/parent_strip.py`` ``add_strip_arguments``, which ``woof run``
#: carries.  Held here as literals, not imported, so changing the words at
#: their source fails this test.  ``fold`` is the runner's own normalisation
#: (WRF-Runner ``models/arwen_regional.py``): whitespace collapsed, then lower
#: case where it compares lower case, or the raw text for the flag.
_RUNNER_PHRASES = (
    ("downscale", "explicit parent origin", "lower"),
    ("downscale", "perimeter strip written by the parent", "lower"),
    ("downscale", "edge hold follows the parent frame interval", "lower"),
    ("downscale", "priced with the whole-domain snapshot", "collapse"),
    ("run", "--strip-child-dt", "raw"),
)


def _fold(text, how):
    if how == "raw":
        return text
    text = " ".join(text.split())
    return text.lower() if how == "lower" else text


@pytest.mark.parametrize("columns", ["40", "80", "120", "200"])
def test_the_runners_phrases_are_in_the_help_at_any_width(capsys, monkeypatch, columns):
    monkeypatch.setenv("COLUMNS", columns)
    helps = {}
    for command in ("downscale", "run"):
        with pytest.raises(SystemExit):
            cli_main([command, "--help"])
        helps[command] = capsys.readouterr().out
    for command, phrase, how in _RUNNER_PHRASES:
        assert phrase in _fold(helps[command], how), (columns, command, phrase)
    assert _fold(helps["downscale"], "lower").count("explicit parent origin") == 2


def test_the_runners_phrases_are_in_the_printed_help_of_the_command():
    """The runner reads ``woof <command> --help`` from a pipe, at its default width."""
    env = {key: value for key, value in os.environ.items() if key != "COLUMNS"}
    for command in ("downscale", "run"):
        done = subprocess.run([sys.executable, "-m", "woof", command, "--help"],
                              capture_output=True, text=True, timeout=300, env=env,
                              cwd=Path(__file__).resolve().parents[1])
        assert done.returncode == 0, done.stderr
        for name, phrase, how in _RUNNER_PHRASES:
            if name == command:
                assert phrase in _fold(done.stdout, how), (command, phrase)
