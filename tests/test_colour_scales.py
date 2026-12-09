"""A run's maps keep one colour scale; a user can set one (woof.colour_scales).

THE DEFECT: from 3.0.2 every frame chose its own 2 m temperature range, so the
loop of a narrow-range nest (a 333 m nest of the 1 Feb 2026 Florida freeze)
switched between the standard -60..120 F scale and a shortened one from frame
to frame.  The renderer now holds one scale per product and grid for the run,
in ``<run folder>/colour-scales``, and ``--scale PRODUCT=MIN:MAX[:STEP]`` or
``PRODUCT=standard`` sets one.  The Rust rule is tested in
``rustwx-products`` (``plot_design::held_scale_tests``); these tests hold the
doors that hand it the run folder and the user's scales, and, where this
tree's renderer is built, the pictures themselves.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import struct
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof import colour_scales, rustwx


# --- the option ---------------------------------------------------------------

@pytest.mark.parametrize("text, canonical", [
    ("2m_temperature=25:55", "2m_temperature=25:55"),
    (" 2m_temperature = 25 : 55 : 1 ", "2m_temperature=25:55:1"),
    ("2m_temperature=-10:20:0.5", "2m_temperature=-10:20:0.5"),
    ("2m_dewpoint=Standard", "2m_dewpoint=standard"),
    ("all=standard", "all=standard"),
    ("var:T2=270:300", "var:T2=270:300"),
])
def test_a_scale_term_is_read_in_the_renderers_spelling(text, canonical):
    assert colour_scales.parse_scale(text) == canonical


@pytest.mark.parametrize("text, says", [
    ("2m_temperature", "give PRODUCT=MIN:MAX"),
    ("2m_temperature=25", "is not MIN:MAX"),
    ("2m_temperature=55:25", "is not above the minimum"),
    ("2m_temperature=cold:55", "the minimum 'cold' is not a number"),
    ("2m_temperature=25:nan", "the maximum 'nan' is not a number"),
    ("2m_temperature=25:55:0", "the step 0 is not positive"),
    ("2m_temperature=25:55:40", "wider than the range"),
    ("2m_temperature=0:100:0.01", "at most 1000"),
    ("all=0:10", "all takes only `standard`"),
    ("two words=0:10", "is not a product name"),
])
def test_a_malformed_scale_is_refused_by_name(text, says):
    with pytest.raises(ValueError) as refused:
        colour_scales.parse_scale(text)
    assert says in str(refused.value)
    assert repr(text.strip()) in str(refused.value)


def test_the_same_product_twice_is_refused():
    with pytest.raises(ValueError, match="'2m_temperature' more than once"):
        colour_scales.canonical(["2m_temperature=25:55", "2m_temperature=standard"])


@pytest.mark.parametrize("command", ["render", "go", "downscale", "run"])
def test_every_map_door_takes_scale_and_refuses_a_bad_one(command, capsys):
    import woof.cli as cli

    parser = cli.build_parser()
    sub = next(action for action in parser._actions
               if isinstance(action, argparse._SubParsersAction))
    door = sub.choices[command]
    assert any("--scale" in action.option_strings for action in door._actions), command
    with pytest.raises(SystemExit) as stopped:
        door.parse_args(["--scale", "2m_temperature=55:25"])
    assert stopped.value.code == 2
    assert "is not above the minimum" in capsys.readouterr().err


def test_a_doors_scales_reach_every_render_it_starts(monkeypatch):
    monkeypatch.delenv(colour_scales.SCALES_ENV, raising=False)
    colour_scales.install(SimpleNamespace(scale=["2m_temperature=25:55:1",
                                                 "2m_dewpoint=standard"]))
    assert os.environ[colour_scales.SCALES_ENV] == \
        "2m_temperature=25:55:1;2m_dewpoint=standard"
    from woof.go_cli import render_command

    command = render_command({"render": Path("case/png"), "run": Path("case")},
                             [Path("case/wrfout/wrfout_d01_2026-01-31_18:00:00")])
    assert "--scale=2m_temperature=25:55:1" in command
    assert "--scale=2m_dewpoint=standard" in command


def test_no_scale_leaves_the_render_line_and_environment_alone(monkeypatch):
    monkeypatch.delenv(colour_scales.SCALES_ENV, raising=False)
    colour_scales.install(SimpleNamespace(scale=None))
    assert colour_scales.SCALES_ENV not in os.environ
    from woof.go_cli import render_command

    command = render_command({"render": Path("case/png"), "run": Path("case")},
                             [Path("case/wrfout/wrfout_d01_2026-01-31_18:00:00")])
    assert not any(token.startswith("--scale") for token in command)


def test_a_plans_hold_folder_reaches_the_render_line():
    from woof.go_cli import render_command

    command = render_command({"render": Path("case/png/.live-products-scratch/f"),
                              "scale_hold": Path("case/png/colour-scales"),
                              "run": Path("case")},
                             [Path("case/wrfout/wrfout_d03_2026-01-31_18:00:00")])
    assert f"--scale-hold={Path('case/png/colour-scales')}" in command
    import woof.cli as cli

    args = cli.build_parser().parse_args(
        ["render", "x.nc", f"--scale-hold={Path('case/png/colour-scales')}"])
    assert args.scale_hold == str(Path("case/png/colour-scales"))


def test_frames_drawn_as_they_land_hold_their_scales_in_the_run_not_the_scratch(tmp_path):
    """THE BREAKAGE: every frame drawn as it lands, and the first frame, is
    drawn in a scratch folder of its own, so a hold kept beside each render's
    output would hold one frame each and the loop would still change scale."""

    import test_first_products as first
    import test_live_products as live_tests
    from woof.first_products import FirstProducts
    from woof.live_products import LiveProducts

    renderer = live_tests._Renderer()
    recorder = live_tests._Recorder()
    live = LiveProducts(live_tests._plan(tmp_path), report=recorder.report,
                        warn=recorder.warn, runner=renderer)
    for domain in (2, 3):
        frame, valid = live_tests._frame(tmp_path, domain, 0)
        live.frame_committed(domain=domain, valid_time=valid, path=frame)
    live.stop(timeout=30)
    hold = f"--scale-hold={tmp_path / 'png' / 'colour-scales'}"
    assert renderer.calls and all(hold in command for command in renderer.calls)

    commands = []

    def run(command, **options):
        commands.append(list(command))
        return first._stand_in_renderer()(command, **options)

    early = tmp_path / "early"
    trigger = FirstProducts(first._plan(early), report=first._Recorder().report,
                            warn=first._Recorder().warn, runner=run)
    trigger.frame_committed(domain=1, valid_time=first._VALID, path=first._frame(early))
    trigger.wait(timeout=30.0)
    assert commands and all(f"--scale-hold={early / 'png' / 'colour-scales'}" in c
                            for c in commands)


def _held(folder: Path, name: str, low: float) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(json.dumps({"key": name[:-5], "scale": {
        "levels": [low, low + 1.0], "colors": [[0, 0, 0, 255]]}}))
    return path


@pytest.mark.parametrize("layout", ["forecast", "downscaled-child"])
def test_a_downscaled_child_takes_its_parent_runs_small_grid_scales(tmp_path, layout):
    """THE BREAKAGE (the reporter's freeze case): the 333 m child of a 1 km
    nest chose its own 2 m temperature scale (0..75 F) while the nest held
    20..95 F, so the two loops gave one temperature two colours."""

    if layout == "forecast":
        run = tmp_path / "parent" / "chain"
        frames = run / "run" / "wrfout"
    else:
        run = tmp_path / "parent"
        frames = run
    frames.mkdir(parents=True)
    frame = frames / "wrfout_d03_2026-02-01_09_00_00"
    frame.write_bytes(b"")
    parent_hold = run / "png" / colour_scales.HOLD_FOLDER
    shared = _held(parent_hold, "2m_temperature.small-grids.json", 20.0)
    _held(parent_hold, "2m_temperature.grid-208x160-26.14--84.01.json", -60.0)
    child_render = tmp_path / "child" / "png"

    written = colour_scales.seed_from_parent(frame, child_render)

    child_hold = child_render / colour_scales.HOLD_FOLDER
    assert written == [child_hold / shared.name]
    assert (child_hold / shared.name).read_bytes() == shared.read_bytes()
    # A large grid's own scale is the parent's grid's, not the child's.
    assert sorted(p.name for p in child_hold.iterdir()) == [shared.name]


def test_a_scale_the_child_already_holds_is_kept_and_no_parent_hold_is_no_seed(tmp_path):
    frames = tmp_path / "parent" / "chain" / "run" / "wrfout"
    frames.mkdir(parents=True)
    frame = frames / "wrfout_d03"
    frame.write_bytes(b"")
    child_render = tmp_path / "child" / "png"
    assert colour_scales.seed_from_parent(frame, child_render) == []
    assert not (child_render / colour_scales.HOLD_FOLDER).exists()

    _held(tmp_path / "parent" / "chain" / "png" / colour_scales.HOLD_FOLDER,
          "2m_temperature.small-grids.json", 20.0)
    own = _held(child_render / colour_scales.HOLD_FOLDER, "2m_temperature.small-grids.json", 0.0)
    before = own.read_bytes()
    assert colour_scales.seed_from_parent(frame, child_render) == []
    assert own.read_bytes() == before


def test_the_downscale_door_seeds_the_child_from_the_frame_it_was_cut_from(tmp_path):
    """The child's render is armed with its parent's first frame, so the
    seed runs before the child's first picture."""

    from woof.offline_child_run import _ChildProgress

    frames = tmp_path / "parent" / "chain" / "run" / "wrfout"
    frames.mkdir(parents=True)
    frame = frames / "wrfout_d03"
    frame.write_bytes(b"")
    shared = _held(tmp_path / "parent" / "chain" / "png" / colour_scales.HOLD_FOLDER,
                   "2m_temperature.small-grids.json", 20.0)
    out = tmp_path / "child"
    out.mkdir()
    plan = _ChildProgress().arm_render(outdir=out, render_products="2m_temperature",
                                       parent_frame=frame)
    assert plan is not None
    assert (out / "png" / colour_scales.HOLD_FOLDER / shared.name).read_bytes() == shared.read_bytes()


def test_the_renderer_is_told_the_runs_hold_and_the_users_scales(monkeypatch, tmp_path):
    """The run folder's colour-scales folder and the user's terms reach the
    renderer's environment; an explicit hold folder is kept."""

    seen = {}

    def run(command, **kwargs):
        seen.update(kwargs["env"])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(rustwx.subprocess, "run", run)
    monkeypatch.delenv(colour_scales.SCALE_HOLD_ENV, raising=False)
    monkeypatch.delenv(colour_scales.SCALES_ENV, raising=False)
    rustwx.run_renderer_series(
        tmp_path / "rw_wrfbatch", [tmp_path / "wrfout_d03_2026-02-01_03:00:00"],
        store_root=tmp_path / "store", out_dir=tmp_path / "run",
        products="2m_temperature", frames="all",
        scales=["2m_temperature=25:55:1"],
        scale_hold=tmp_path / "run" / "colour-scales")
    assert seen[colour_scales.SCALES_ENV] == "2m_temperature=25:55:1"
    assert seen[colour_scales.SCALE_HOLD_ENV] == str(tmp_path / "run" / "colour-scales")

    seen.clear()
    monkeypatch.setenv(colour_scales.SCALE_HOLD_ENV, str(tmp_path / "mine"))
    rustwx.run_renderer_series(
        tmp_path / "rw_wrfbatch", [tmp_path / "wrfout_d03_2026-02-01_03:00:00"],
        store_root=tmp_path / "store", out_dir=tmp_path / "run",
        products="2m_temperature", frames="all",
        scale_hold=tmp_path / "run" / "colour-scales")
    assert seen[colour_scales.SCALE_HOLD_ENV] == str(tmp_path / "mine")
    assert colour_scales.SCALES_ENV not in seen


def test_the_render_door_holds_scales_in_its_run_folder(monkeypatch, tmp_path):
    """``render_wrfouts_rust`` with no hold named keeps it in ``<outdir>/colour-scales``."""

    import woof.render as render

    calls = []
    monkeypatch.setattr(render, "require_renderer", lambda: tmp_path / "rw_wrfbatch")
    monkeypatch.setattr(render, "_available_window_request",
                        lambda *a, **k: ("2m_temperature", []))
    monkeypatch.setattr(render, "_domain_tag", lambda path: "d03")
    monkeypatch.setattr(render, "_grid_spacing_m", lambda path: 333.0)

    def run_renderer(renderer, path, **kwargs):
        calls.append(kwargs)
        return [], [], []

    monkeypatch.setattr(rustwx, "run_renderer", run_renderer)
    # Underscores, the name the package writes on Windows: ":" is not a legal Windows file name
    # character, so the colon spelling made this test fail on the hosted Windows runner (Errno 22).
    frame = tmp_path / "wrfout_d03_2026-02-01_03_00_00"
    frame.write_bytes(b"")
    render.render_wrfouts_rust([frame], products="2m_temperature", timeidx=None,
                               outdir=tmp_path / "run", size=None,
                               scales=["2m_temperature=standard"])
    assert calls[0]["scale_hold"] == tmp_path / "run" / "colour-scales"
    assert calls[0]["scales"] == ["2m_temperature=standard"]
    with pytest.raises(ValueError, match="is not above"):
        render.render_wrfouts_rust([frame], products="2m_temperature",
                                   timeidx=None, outdir=tmp_path / "run",
                                   size=None, scales=["2m_temperature=9:1"])


def test_a_scale_no_picture_carries_is_named():
    written = [Path("run/d03-1km/2m_temperature/2026-02-01/arwen_wrf_f009.png")]
    assert colour_scales.unused_notice(["2m_temperature=25:55"], written) is None
    note = colour_scales.unused_notice(["2m_temprature=25:55", "all=standard"], written)
    assert "'2m_temprature'" in note and "'all'" not in note


# --- the pictures (this tree's renderer) -----------------------------------------

def _renderer_gate() -> tuple[bool, str]:
    renderer = rustwx.find_renderer()
    if renderer is None:
        return False, "rust renderer not built"
    from woof.render import renderer_refusal

    reason = renderer_refusal(renderer)
    return (reason is None), (reason or "")


_USABLE, _WHY = _renderer_gate()
needs_renderer = pytest.mark.skipif(not _USABLE, reason=_WHY)

def _write_nest_frame(path: Path, stamp: str, t2_low_f: float, t2_high_f: float):
    """A 1 km nest frame (32 x 24 km: a small grid) whose 2 m temperature runs
    smoothly from ``t2_low_f`` to ``t2_high_f`` F west to east."""

    from woof.io.wrfout import WrfoutWriter, wrf_global_attrs
    import test_render_rust as base

    grid = SimpleNamespace(truelat1=28.0, truelat2=29.0, stand_lon=-80.8,
                           ref_lat=28.4, ref_lon=-80.8)
    attrs = wrf_global_attrs(
        grid, datetime.datetime(2026, 1, 31, 18), grid_id=3, parent_id=2,
        i_parent_start=5, j_parent_start=5, parent_grid_ratio=3, dt=6.0)
    ramp_f = np.linspace(t2_low_f, t2_high_f, base._NX, dtype=np.float64)
    kelvin = (np.broadcast_to(ramp_f, (base._NY, base._NX)) - 32.0) * 5.0 / 9.0 + 273.15
    with WrfoutWriter(path, nx=base._NX, ny=base._NY, nz=base._NZ, dx=1000.0,
                      dy=1000.0, global_attrs=attrs) as writer:
        fields = base._frame(seed=11)
        fields["T2"] = kelvin.astype(np.float32)
        writer.write_frame(stamp, fields)
    return path


def _png_rows(path: Path) -> list[bytes]:
    """The decoded RGBA rows of a non-interlaced 8-bit PNG (no image library)."""

    data = Path(path).read_bytes()
    pos, chunks = 8, []
    width = height = colour = 0
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        kind, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + length]
        if kind == b"IHDR":
            width, height, _depth, colour = struct.unpack(">IIBB", body[:10])
        elif kind == b"IDAT":
            chunks.append(body)
        pos += 12 + length
    channels = {6: 4, 2: 3}[colour]
    raw = zlib.decompress(b"".join(chunks))
    stride, rows, previous = width * channels, [], bytearray(width * channels)
    for row in range(height):
        start = row * (stride + 1)
        kind, line = raw[start], bytearray(raw[start + 1:start + 1 + stride])
        for i in range(stride):
            left = line[i - channels] if i >= channels else 0
            up = previous[i]
            corner = previous[i - channels] if i >= channels else 0
            if kind == 1:
                line[i] = (line[i] + left) & 255
            elif kind == 2:
                line[i] = (line[i] + up) & 255
            elif kind == 3:
                line[i] = (line[i] + (left + up) // 2) & 255
            elif kind == 4:
                p = left + up - corner
                pa, pb, pc = abs(p - left), abs(p - up), abs(p - corner)
                line[i] = (line[i] + (left if pa <= pb and pa <= pc else up if pb <= pc else corner)) & 255
        rows.append(bytes(line))
        previous = line
    return rows


def _colour_bar(path: Path) -> bytes:
    """The right-hand strip of a map where the colour bar and its labels sit."""

    rows = _png_rows(path)
    width, height = len(rows[0]) // 4, len(rows)
    # Below the header (valid time, lead) and above the footer.
    return b"".join(row[(width - 90) * 4:] for row in rows[height // 6:height * 9 // 10])


@needs_renderer
def test_two_frames_drawn_by_two_renders_share_one_scale(tmp_path, monkeypatch):
    """A nest loop drawn frame by frame, as a forecast draws its frames as they
    land: the first frame (47-55 F) sets the 2 m temperature scale, and the
    second (33-38 F), drawn by another render into the same run folder, is drawn
    on it -- the colour bar is the same picture.  Before, the second frame drew
    its own 30-40 F range."""

    import woof.cli as cli

    monkeypatch.delenv(colour_scales.SCALES_ENV, raising=False)
    monkeypatch.delenv(colour_scales.SCALE_HOLD_ENV, raising=False)
    first = _write_nest_frame(tmp_path / "in1" / "wrfout_d03_2026-01-31_18:00:00",
                              "2026-01-31_18:00:00", 47.0, 55.0)
    second = _write_nest_frame(tmp_path / "in2" / "wrfout_d03_2026-01-31_19:00:00",
                               "2026-01-31_19:00:00", 33.0, 38.0)
    run = tmp_path / "png"
    for frame in (first, second):
        rc = cli.main(["render", str(frame), "--engine", "rust", "--products",
                       "2m_temperature", "--run-stamp", "off", "--out", str(run)])
        assert rc == 0
    pictures = sorted(run.rglob("*2m_temperature*/**/*.png")) or sorted(run.rglob("*.png"))
    assert len(pictures) == 2, pictures
    held = json.loads((run / "colour-scales" / "2m_temperature.small-grids.json").read_text())
    assert (held["scale"]["levels"][0], held["scale"]["levels"][-1]) == (15.0, 85.0)
    assert _colour_bar(pictures[0]) == _colour_bar(pictures[1])


@needs_renderer
def test_a_user_range_draws_every_frame_on_it(tmp_path, monkeypatch):
    import woof.cli as cli

    monkeypatch.delenv(colour_scales.SCALES_ENV, raising=False)
    monkeypatch.delenv(colour_scales.SCALE_HOLD_ENV, raising=False)
    first = _write_nest_frame(tmp_path / "in1" / "wrfout_d03_2026-01-31_18:00:00",
                              "2026-01-31_18:00:00", 47.0, 55.0)
    second = _write_nest_frame(tmp_path / "in2" / "wrfout_d03_2026-01-31_19:00:00",
                               "2026-01-31_19:00:00", 33.0, 38.0)
    bars = []
    for index, frame in enumerate((first, second)):
        run = tmp_path / f"png{index}"
        rc = cli.main(["render", str(frame), "--engine", "rust", "--products",
                       "2m_temperature", "--run-stamp", "off", "--out", str(run),
                       "--scale", "2m_temperature=25:55:1"])
        assert rc == 0
        (picture,) = sorted(run.rglob("*.png"))
        bars.append(_colour_bar(picture))
        # A user scale is not held: nothing is fitted for that product.
        assert not (run / "colour-scales" / "2m_temperature.small-grids.json").exists()
    # Two separate run folders, no hold between them, and still one scale.
    assert bars[0] == bars[1]


@needs_renderer
def test_a_malformed_environment_scale_stops_the_renderer_by_name(tmp_path, monkeypatch):
    import subprocess

    renderer = rustwx.find_renderer()
    env = dict(os.environ, RUSTWX_SCALES="2m_temperature=55:25")
    done = subprocess.run([str(renderer), "--abi"], capture_output=True, text=True, env=env)
    assert done.returncode == 2
    assert "RUSTWX_SCALES" in done.stderr and "is not above the minimum" in done.stderr


def test_a_malformed_environment_scale_is_refused_by_name_before_the_renderer_probe(tmp_path, monkeypatch):
    """THE BREAKAGE: the renderer refuses a malformed RUSTWX_SCALES before
    its --help probe, so `woof render` blamed the renderer itself ("failed
    its contract check ... corrupt, stale, or built for another platform")."""

    from woof import render

    monkeypatch.setenv(colour_scales.SCALES_ENV, "2m_temperature=abc")
    probed = []
    monkeypatch.setattr(render, "require_renderer", lambda: probed.append(1))
    with pytest.raises(ValueError, match=r"RUSTWX_SCALES='2m_temperature=abc' is refused: .*'abc' is not MIN:MAX"):
        render.render_wrfouts_rust([tmp_path / "wrfout_d01"], products="2m_temperature",
                                   timeidx=None, outdir=tmp_path / "maps", size=None)
    assert probed == []


@pytest.mark.parametrize("command", ["render", "go", "downscale"])
def test_a_map_door_refuses_a_malformed_environment_scale_before_it_runs(command, monkeypatch, capsys):
    monkeypatch.setenv(colour_scales.SCALES_ENV, "2m_temperature=55:25")
    args = SimpleNamespace(command=command, scale=None)
    with pytest.raises(SystemExit) as stopped:
        colour_scales.install(args)
    assert stopped.value.code == 2
    assert "RUSTWX_SCALES='2m_temperature=55:25' is refused" in capsys.readouterr().err
    # --scale on the line wins over the environment, and a door without maps is left alone.
    colour_scales.install(SimpleNamespace(command=command, scale=["2m_temperature=25:55:1"]))
    assert os.environ[colour_scales.SCALES_ENV] == "2m_temperature=25:55:1"
    monkeypatch.setenv(colour_scales.SCALES_ENV, "2m_temperature=55:25")
    colour_scales.install(SimpleNamespace(command="fetch"))
