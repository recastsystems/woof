"""A resumed run's maps keep the colour scales the run held before its checkpoint.

THE BREAKAGE (gpuwm 3.0.15 real-case run c3, the 31 Mar 2023 Iowa squall line,
345 x 325 at 960 m, `woof run --met-em` killed after its 21:10Z checkpoint and
resumed with `--restart`): the resumed segment drew into
``segment-001/png/run-.../`` with an empty ``colour-scales``, so its first frame
chose its own scales and 2 m temperature fell back to the standard -60..120 F
scale, while the run had held its first frame's 35..105 F; the histories were
byte-identical.  `woof go --restart` draws into a new run folder and lost the
scales the same way.  The resumed run's hold now starts with the scales the run
that wrote the checkpoint held (``colour_scales.seed_from_restart``), for every
render of the run: the frames drawn as they land, the first frame and the
end-of-run batch.
"""
from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

from woof import colour_scales, go_cli, runplan, stage_cli, wrfinput_forecast
from woof.first_products import FirstProducts
from woof.live_products import LiveProducts
from test_live_products import _Recorder, _Renderer, _context
from test_restart import _sealed_tree_fixture
from woof.io.restart import write_tree_restart

# The first leg's stamped map folder under the met_em door's png/, and the
# key a 345 x 325 grid holds its 2 m temperature under.
FIRST_LEG = "run-20261212-210707Z_i202303311900Z"
T2_KEY = "2m_temperature.grid-345x325-39.94--96.36.json"


def _held(folder: Path, name: str, low: float, high: float) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(json.dumps({"key": name[:-5], "scale": {
        "levels": [low, (low + high) / 2.0, high],
        "colors": [[0, 0, 255, 255], [255, 0, 0, 255]]}}))
    return path


def _checkpoint(tmp_path, monkeypatch, folder: Path):
    """A real sealed checkpoint at +1 h, written into ``folder``, with the
    run's +0 h and +1 h frames saved beside it in ``folder/wrfout``."""

    model, start = _sealed_tree_fixture(monkeypatch, forcing_count=3,
                                       run_seconds=7200, payload_seed=91)
    checkpoint = write_tree_restart(folder, model, start + timedelta(hours=1))
    saved = {}
    for hour in (0, 1):
        path = folder / "wrfout" / f"wrfout_d01_{start + timedelta(hours=hour):%Y-%m-%d_%H_%M_%S}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"saved hour {hour}".encode())
        saved[hour] = path
    return checkpoint, start, saved


def _resumed_frame(folder: Path, start, hour: int):
    valid = start + timedelta(hours=hour)
    frame = folder / "wrfout" / f"wrfout_d01_{valid:%Y-%m-%d_%H_%M_%S}"
    frame.parent.mkdir(parents=True, exist_ok=True)
    frame.write_bytes(b"resumed frame")
    return frame, valid


def _hold_of(command) -> Path:
    flag = next(part for part in command if part.startswith("--scale-hold="))
    return Path(flag.partition("=")[2])


def test_the_run_door_resumes_on_the_scales_its_first_leg_held(tmp_path, monkeypatch):
    """`woof run --met-em/--wrfinput --restart`: the door's plan carries the
    checkpoint, and the resumed segment's frames are drawn on the first leg's
    held scale (3.0.15: on a scale of their own)."""

    run = tmp_path / "outer"
    checkpoint, start, _saved = _checkpoint(tmp_path, monkeypatch, run)
    held = _held(run / "png" / FIRST_LEG / colour_scales.HOLD_FOLDER, T2_KEY, 35.0, 105.0)
    segment = run / "segment-001"
    segment.mkdir()

    plan = wrfinput_forecast.door_render_plan(
        segment, render_products="2m_temperature", init=start, restart=checkpoint)
    assert plan["restart"] == checkpoint
    assert plan["render"].parent == segment / "png"

    renderer, recorder = _Renderer(), _Recorder()
    live = LiveProducts(plan, report=recorder.report, warn=recorder.warn, runner=renderer)
    for hour in (2, 3):
        frame, valid = _resumed_frame(segment, start, hour)
        live.frame_committed(domain=1, valid_time=valid, path=frame)
    live.stop(timeout=30)

    hold = plan["render"] / colour_scales.HOLD_FOLDER
    assert renderer.calls and all(_hold_of(command) == hold for command in renderer.calls)
    assert (hold / held.name).read_bytes() == held.read_bytes()


def test_the_run_doors_own_renders_carry_the_checkpoint(tmp_path, monkeypatch):
    """The renders the door arms in its worker (the first frame and every
    frame as it lands) hold the resumed run's scales, and the first new whole
    hour is drawn with the hour saved before the checkpoint, as on `woof go`."""

    from woof import live_products

    monkeypatch.setattr(live_products, "catalog_windowed_slugs",
                        lambda: frozenset({"qpf_1h"}))
    run = tmp_path / "outer"
    checkpoint, start, saved = _checkpoint(tmp_path, monkeypatch, run)
    held = _held(run / "png" / FIRST_LEG / colour_scales.HOLD_FOLDER, T2_KEY, 35.0, 105.0)
    segment = run / "segment-001"
    segment.mkdir()
    plan = wrfinput_forecast.door_render_plan(
        segment, render_products="2m_temperature,qpf_1h", init=start, restart=checkpoint)

    from test_first_products import _stand_in_renderer

    calls = []

    def renderer(command, **options):
        calls.append(list(command))
        return _stand_in_renderer()(command, **options)

    monkeypatch.setattr(live_products, "early_render_runner", renderer)
    renders = wrfinput_forecast.arm_door_first_products(plan, outdir=segment, started=0.0)
    assert renders is not None
    frame, valid = _resumed_frame(segment, start, 2)
    renders.frame_committed(domain=1, valid_time=valid, path=frame)
    renders.wait(30)

    hold = plan["render"] / colour_scales.HOLD_FOLDER
    first = calls[0]
    assert _hold_of(first) == hold
    assert (hold / held.name).read_bytes() == held.read_bytes()
    assert _context(first) == [saved[1]]


def test_go_restart_draws_on_the_scales_of_the_run_it_continues(tmp_path, monkeypatch):
    """`woof go --restart`: a new run folder, whose chain renders take the
    scales of the run folder that wrote the checkpoint (chain/run -> chain/png)."""

    earlier = tmp_path / "case" / "run-20261212-205800Z_i202611180600Z" / "chain"
    checkpoint, start, _saved = _checkpoint(tmp_path, monkeypatch, earlier / "run")
    held = _held(earlier / "png" / colour_scales.HOLD_FOLDER,
                 "2m_temperature.small-grids.json", 40.0, 115.0)
    resumed = tmp_path / "case" / "run-20261212-213000Z_i202611180600Z"
    plan = runplan._chain_render_plan(
        SimpleNamespace(run_options={"restart": str(checkpoint),
                                     "render_products": "2m_temperature"}),
        forecast_dir=resumed / "chain" / "run", run_dir=resumed)
    assert plan["render"] == resumed / "chain" / "png"

    commands = []

    def run(command, **options):
        commands.append(list(command))
        from test_first_products import _stand_in_renderer
        return _stand_in_renderer()(command, **options)

    trigger = FirstProducts(plan, report=_Recorder().report, warn=_Recorder().warn,
                            runner=run)
    frame, valid = _resumed_frame(resumed / "chain" / "run", start, 2)
    trigger.frame_committed(domain=1, valid_time=valid, path=frame)
    trigger.wait(timeout=30.0)

    hold = resumed / "chain" / "png" / colour_scales.HOLD_FOLDER
    assert commands and _hold_of(commands[0]) == hold
    assert (hold / held.name).read_bytes() == held.read_bytes()


def test_the_end_of_run_batch_of_a_resumed_run_is_drawn_on_the_held_scales(tmp_path, monkeypatch):
    """The batch holds its scales in <render>/colour-scales; for a resumed
    run that folder has the run's scales before the batch's renderer starts."""

    from test_first_products import _a_box_that_can_draw

    _a_box_that_can_draw(monkeypatch)
    run = tmp_path / "outer"
    checkpoint, start, _saved = _checkpoint(tmp_path, monkeypatch, run)
    held = _held(run / "png" / FIRST_LEG / colour_scales.HOLD_FOLDER, T2_KEY, 35.0, 105.0)
    segment = run / "segment-001"
    for hour in (2, 3):
        _resumed_frame(segment, start, hour)
    render = segment / "png" / "run-20261212-211600Z_i202303311900Z"
    render.mkdir(parents=True)
    seen = []

    def stage(label, command, **options):
        copy = render / colour_scales.HOLD_FOLDER / held.name
        seen.append((copy.read_bytes() if copy.exists() else None, list(command)))

    monkeypatch.setattr(go_cli, "_run_stage", stage)
    plan = {"run": segment, "wrfout_dir": segment / "wrfout", "render": render,
            "restart": checkpoint, "render_products": "2m_temperature"}
    assert go_cli._render_stage(plan, explain=False, observer=None)
    assert seen and seen[0][0] == held.read_bytes()
    assert seen[0][1][seen[0][1].index("--out") + 1] == str(render)


def test_the_sim_doors_end_of_run_render_carries_the_checkpoint(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(go_cli, "_render_stage", lambda plan, **kw: seen.append(plan) or True)
    checkpoint = tmp_path / "old" / "gpuwmrst_d01_2026-11-18_07_00_00.npz"
    stage_cli._finish_sim_pictures(tmp_path / "run", "2m_temperature", None,
                                   explain=False, restart=checkpoint)
    assert seen[0]["restart"] == checkpoint
    stage_cli._finish_sim_pictures(tmp_path / "run", "2m_temperature", None, explain=False)
    assert seen[1]["restart"] is None


def test_the_scales_come_from_the_checkpoints_own_run_first_segment_first(tmp_path):
    """The run folder's scales first, then each segment up to the checkpoint's
    own; a later segment resumed beside it, and the resumed run's own folder,
    are not sources; a scale the resumed folder already has is kept."""

    run = tmp_path / "outer"
    first = _held(run / "png" / FIRST_LEG / colour_scales.HOLD_FOLDER, T2_KEY, 35.0, 105.0)
    # The first leg did not draw wind; its first resumed segment did.
    wind = _held(run / "segment-001" / "png" / "run-20261212-211600Z" / colour_scales.HOLD_FOLDER,
                 "10m_wind_speed_and_direction.grid-345x325-39.94--96.36.json", 0.0, 100.0)
    _held(run / "segment-001" / "png" / "run-20261212-211600Z" / colour_scales.HOLD_FOLDER,
          T2_KEY, -60.0, 120.0)
    later = _held(run / "segment-002" / "png" / "run-20261212-212200Z" / colour_scales.HOLD_FOLDER,
                  "mslp.grid-345x325-39.94--96.36.json", 980.0, 1040.0)
    checkpoint = run / "segment-001" / "gpuwmrst_d01_2023-03-31_21_40_00.npz"

    assert colour_scales.restart_hold_folders(checkpoint) == [
        first.parent, wind.parent]
    target = run / "segment-003" / "png" / "run-20261212-213000Z" / colour_scales.HOLD_FOLDER
    own = _held(target, "composite_reflectivity.grid-345x325-39.94--96.36.json", 5.0, 75.0)
    before = own.read_bytes()
    written = colour_scales.seed_from_restart(checkpoint, target)

    assert sorted(path.name for path in written) == sorted([first.name, wind.name])
    assert (target / T2_KEY).read_bytes() == first.read_bytes()
    assert (target / wind.name).read_bytes() == wind.read_bytes()
    assert own.read_bytes() == before
    assert not (target / later.name).exists()
    # Seeding a folder the lineage itself holds copies nothing onto itself,
    # and keeps the scale that folder already has.
    kept = (wind.parent / T2_KEY).read_bytes()
    assert colour_scales.seed_from_restart(checkpoint, wind.parent) == []
    assert (wind.parent / T2_KEY).read_bytes() == kept


def test_a_run_that_held_nothing_seeds_nothing(tmp_path):
    run = tmp_path / "outer"
    run.mkdir()
    checkpoint = run / "gpuwmrst_d01_2023-03-31_21_10_00.npz"
    target = run / "segment-001" / "png" / "run-20261212-211600Z" / colour_scales.HOLD_FOLDER
    assert colour_scales.restart_hold_folders(checkpoint) == []
    assert colour_scales.seed_from_restart(checkpoint, target) == []
    assert not target.exists()
    plan = {"render": target.parent, "restart": None}
    assert colour_scales.run_hold(plan) == target
    assert not target.exists()
