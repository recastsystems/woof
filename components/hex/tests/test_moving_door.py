"""The installed moving-region door: ``woof hex moving``.

THE BREAKAGE THESE PREVENT (release 0.4.0 readiness B6): the moving nest ran
only through the source tree's tools/moving48 shell controller, which was
bound to one rented host's card queue and work folders, so no install could
run it and the public export refused those files.  The door now lives in the
package; these checks hold its surface, its child commands and its process
handling, with no card and no assets.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof.hex.cli import build_parser, main

TREE = Path(__file__).resolve().parents[1]
CASES = TREE / "verification" / "moving48" / "cases"


def _box_tokens() -> tuple[str, ...]:
    """A rented host's work root, and its card queue's names, which are the project's own: those are read from the
    private pattern file (``host_tokens``; HEX_PRIVATE_PATTERNS names it, and it is never packaged). THE BREAKAGE:
    this file spelled them in pieces, so every source package carried them."""
    tokens = ["/" + "work/"]
    path = os.environ.get("HEX_PRIVATE_PATTERNS")
    if path:
        tokens += json.loads(Path(path).read_text(encoding="utf-8"))["host_tokens"]
    return tuple(tokens)


BOX_TOKENS = _box_tokens()


def _case(tmp_path: Path, **changes) -> Path:
    case = json.loads((CASES / "tc-wp-2025110300.json").read_text())
    case.update(changes)
    path = tmp_path / "case.json"
    path.write_text(json.dumps(case))
    return path


def test_every_moving_command_is_reachable_from_the_console_door():
    parser = build_parser()
    moving = parser._subparsers._group_actions[0].choices["moving"]
    commands = set(moving._subparsers._group_actions[0].choices)
    assert {"follow", "check", "stage", "prepare", "prepare-member", "run", "fixed", "summarize",
            "operator", "zone"} <= commands
    arguments = parser.parse_args(["moving", "run", "--case", "c.json", "--casedir", "d", "--out", "r",
                                   "--hours", "6"])
    assert arguments.engine is None and arguments.device is None and arguments.members is None
    assert arguments.hold_for_member_seconds == 1800


def test_the_console_door_still_imports_without_numpy():
    # The render door must open on a node whose Python has no numpy; adding the
    # moving parser must not pull it in at parser build time.
    code = ("import sys, builtins\n"
            "real = builtins.__import__\n"
            "def guard(name, *a, **k):\n"
            "    if name == 'numpy' or name.startswith('numpy.'):\n"
            "        raise ImportError('numpy blocked')\n"
            "    return real(name, *a, **k)\n"
            "builtins.__import__ = guard\n"
            "from woof.hex.moving_door import add_moving_parser\n"
            "import argparse\n"
            "p = argparse.ArgumentParser(); add_moving_parser(p.add_subparsers())\n"
            "print('ok')\n")
    env = dict(os.environ, PYTHONPATH=str(TREE / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_member_specs_come_from_the_case_alone(tmp_path):
    from woof.hex.moving_case import frame_spec, load_case, member_name, spec, stitch

    case = load_case(_case(tmp_path))
    lat, lon = case["storm"]["initial_center_deg"]
    body = spec(case, "start", lat, lon)
    # corridor: fixed rings about each corridor centre, then the moving 6 km ring and the fine cap
    fine = body["regions"][-1]
    assert fine["shape"]["center_deg"] == [lat, lon]
    assert fine["spacing_km"] == case["mesh"]["fine_km"]
    assert fine["shape"]["radius_km"] == case["mesh"]["fine_radius_km"]
    frame = frame_spec(case)
    assert frame["regions"] and body["regions"][:len(frame["regions"])] == frame["regions"]
    moving = body["regions"][len(frame["regions"]):]
    assert all(r["shape"]["center_deg"] == [lat, lon] for r in moving)
    assert [r["spacing_km"] for r in moving] == [6.0, case["mesh"]["fine_km"]]
    radii = stitch(case)
    assert radii["outer_radius_km"] > radii["inner_radius_km"] > case["mesh"]["fine_radius_km"]
    assert member_name(10.5, 128.8) == "mn01050e12880"
    assert member_name(-5.0, -60.0) == "ms00500e30000"


def test_case_refusals_name_what_is_missing(tmp_path):
    from woof.hex.moving_case import MovingCaseError, load_case

    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"start_time": "2025-11-03_00:00:00"}))
    with pytest.raises(MovingCaseError, match="lacks dt_seconds, n_levels, vertical_spec, storm, mesh"):
        load_case(path)
    assert main(["moving", "fixed", "--case", str(path), "--casedir", str(tmp_path), "--out",
                 str(tmp_path / "r"), "--hours", "1"]) == 2


def test_vertical_spec_resolves_in_the_tree_and_from_the_package(tmp_path):
    from woof.hex.moving_case import load_case, resolve_vertical_spec

    in_tree = resolve_vertical_spec(load_case(CASES / "tc-wp-2025110300.json"))
    assert in_tree == TREE / "verification" / "vertical-specs" / "tc55-v1.json"
    # A case copied away from the tree finds the packaged spec of the same name.
    packaged = resolve_vertical_spec(load_case(_case(tmp_path)))
    assert packaged.parent.name == "countries" and packaged.name == "tc55-v1.json"
    assert json.loads(packaged.read_text()) == json.loads(in_tree.read_text())


def test_segments_are_this_interpreter_running_the_forecast_door(tmp_path):
    from woof.hex.moving_case import load_case
    from woof.hex.moving_run import segment_command

    case = load_case(_case(tmp_path))
    member = dict(name="start", mesh="start", grid="g.nc", static="s.nc", init="i.nc", dt_seconds=18.75)
    cmd = segment_command(case, member, tmp_path / "seg", 48.0, 60.0, None, init_source="gfs analysis")
    assert cmd[:4] == [sys.executable, "-m", "woof.hex.cli", "forecast"]
    assert "--gpuwm-checkout" not in cmd  # the installed engine by default
    assert cmd[cmd.index("--dt") + 1] == "18.75"
    assert cmd[-len(case["physics_args"]):] == case["physics_args"]
    with_engine = segment_command(case, member, tmp_path / "seg", 1.0, 60.0, "/engine", init_source="x")
    assert with_engine[with_engine.index("--gpuwm-checkout") + 1] == "/engine"


def test_segment_environment_sets_run_state_and_keeps_knobs(tmp_path, monkeypatch):
    # G0's card leg runs inside a lease that sets CUDA_VISIBLE_DEVICES to one card; this test names card indexes
    # of its own, so it starts from a process that sees every card (it failed under the lease, 3 Dec 2026).
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    from woof.hex.moving_run import Controller

    monkeypatch.setenv("WOOF_HEX_MOVING_OPERATOR", "stale-operator.npz")
    monkeypatch.setenv("WOOF_HEX_MOVING_CHECKPOINT_IN", "stale.pkl")
    monkeypatch.setenv("WOOF_HEX_MOVING_BALANCE", "0")
    fake = SimpleNamespace(a=SimpleNamespace(seal_every_hours=12.0, device="1"))
    member = dict(mesh_rows=str(tmp_path / "rows.json"))
    env = Controller.segment_env(fake, member, tmp_path / "control", tmp_path / "b.pkl", None, None, None)
    assert "WOOF_HEX_MOVING_OPERATOR" not in env and "WOOF_HEX_MOVING_CHECKPOINT_IN" not in env
    assert env["WOOF_HEX_MOVING_BALANCE"] == "0"  # a comparison knob passes through
    assert env["CUDA_VISIBLE_DEVICES"] == "1"
    assert env["WOOF_HEX_MOVING_CHECKPOINT_OUT"] == str(tmp_path / "b.pkl")
    zone = Controller.segment_env(fake, member, tmp_path / "c", tmp_path / "b.pkl", tmp_path / "in.pkl",
                                  tmp_path / "a--b.zone.npz", None)
    assert zone["WOOF_HEX_MOVING_ZONE"].endswith("a--b.zone.npz")
    assert zone["WOOF_HEX_MOVING_CHECKPOINT_IN"] == str(tmp_path / "in.pkl")


@pytest.mark.parametrize('whole_domain', [False, True])
def test_corridor_transfer_selection_reaches_carrier_and_survives_resume(tmp_path, monkeypatch, whole_domain):
    """Corridor geometry used to force zone carry, bypassing the all-domain balance solver."""
    from woof.hex.moving_run import Controller
    from woof.hex import moving_members

    case = _case(tmp_path)
    monkeypatch.setattr(Controller, 'adopt_start_member', lambda self: 'start')
    monkeypatch.setattr(Controller, 'read_member', lambda *args: dict(mesh_rows='rows.json', status='ready'))
    monkeypatch.setattr(moving_members, 'read_stage', lambda path: dict(source='gfs'))
    argv = ['moving', 'run', '--case', str(case), '--casedir', str(tmp_path / 'case'),
            '--out', str(tmp_path / 'run'), '--hours', '6']
    if whole_domain:
        argv.append('--whole-domain-remap')
    else:
        argv.append('--forecast-arg=--physics-suite=arwen_mpas_column')   # the zone carry is the ArWen route's
    controller = Controller(build_parser().parse_args(argv))
    assert controller.stitch and controller.a.zone_carry  # geometry is unchanged
    path = controller.operator_path('start', 'next')
    env = controller.segment_env(dict(mesh_rows='rows.json'), tmp_path / 'control', tmp_path / 'out.pkl',
                                 tmp_path / 'in.pkl', path, 'source.nc')
    assert ('WOOF_HEX_MOVING_OPERATOR' in env) == whole_domain
    assert ('WOOF_HEX_MOVING_ZONE' in env) != whole_domain
    resumed = Controller(build_parser().parse_args([*argv, '--resume']))
    assert resumed.state['transfer'] == controller.state['transfer']
    changed = [value for value in argv if value != '--whole-domain-remap']
    if not whole_domain:
        changed.append('--whole-domain-remap')
    else:
        changed.append('--forecast-arg=--physics-suite=arwen_mpas_column')
    with pytest.raises(SystemExit, match='retain the original transfer route'):
        Controller(build_parser().parse_args([*changed, '--resume']))


@pytest.mark.skipif(os.name != "posix" or shutil.which("sh") is None, reason="process groups are POSIX")
def test_stopping_a_child_stops_its_whole_tree(tmp_path):
    from woof.hex.moving_run import start_child, stop_process_tree

    marker = tmp_path / "grandchild.pid"
    with (tmp_path / "log").open("w") as log:
        proc = start_child(["sh", "-c", f"sleep 300 & echo $! > {marker}; wait"], stdout=log)
    for _ in range(100):
        if marker.is_file() and marker.read_text().strip():
            break
        time.sleep(0.05)
    grandchild = int(marker.read_text())
    stop_process_tree(proc, grace_seconds=10)
    assert proc.poll() is not None
    for _ in range(100):
        if not _running(grandchild):
            break
        time.sleep(0.05)
    else:
        os.kill(grandchild, signal.SIGKILL)
        pytest.fail("the grandchild outlived its stopped parent")


def _running(pid: int) -> bool:
    """True while the process runs. A stopped grandchild whose parent died is reaped by the nearest child subreaper,
    and under one that reaps late (G0's card lease runner, 3 Dec 2026) it stays a zombie for a while: dead, not running."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        return pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return not pathlib.Path("/proc/self").exists()
    except ProcessLookupError:
        # Reaped between the open and the read (seen once in the 0.7.8 gate at a load of 111): gone, so not running.
        return False


def test_no_moving_file_is_bound_to_a_host_queue_or_work_root():
    files = sorted((TREE / ".." / ".." / "woof" / "hex").glob("moving_*.py")) + [TREE / ".." / ".." / "woof" / "hex" / "storm_tracker.py"]
    files += sorted((TREE / "tools" / "moving48").glob("*"))
    files += [TREE / "tools" / "run_moving_patch.py"]
    files += sorted((TREE / "tools" / "moving_jolt").glob("*"))
    hits = [f"{path.relative_to(TREE)}: {token}" for path in files if path.is_file()
            for token in BOX_TOKENS if token in path.read_text(errors="replace")]
    assert hits == []
    # The host runtime file the shell controller sourced is gone, and nothing sources it.
    assert not (TREE / "tools" / "moving48" / "runtime.sh").exists()
    assert not [p.name for p in (TREE / "tools" / "moving48").glob("*.sh") if "runtime.sh" in p.read_text()]


def test_check_refuses_lts_on_the_cpu_and_a_missing_reference_arm(tmp_path):
    from woof.hex.moving_jolt_check import run_check

    with pytest.raises(ValueError, match="CUDA only"):
        run_check(tmp_path, device="cpu", lts=True)
    with pytest.raises(ValueError, match="fixed arm is the reference"):
        run_check(tmp_path, device="cpu", arms=("baseline", "balanced"))


def test_check_verdict_grades_the_balanced_arm_only():
    from woof.hex.moving_jolt_check import MOVE_STEPS, STEPS, evaluate

    def arm(scale, error=0.0):
        rows = [dict(w=1.0, dpdt=1.0) for _ in range(STEPS)]
        for step in MOVE_STEPS:
            rows[step] = dict(w=scale, dpdt=scale)
        budget = dict(before=1.0, after=1.0 + error, absolute_error=error)
        # One budget per move, each stamped with its move time, as _run_arm records them.
        return dict(rows=rows, budgets=[dict(time=s * 30.0, mass=budget, theta_mass=budget,
                                             tracers={"passive": budget}) for s in MOVE_STEPS])

    good = evaluate(dict(fixed=arm(1.0), baseline=arm(16.0), balanced=arm(1.01, 3e-10)), limit=1.5, budget=1e-9)
    assert good["verdict"]["passed"] and good["verdict"]["baseline_worst_jolt"] == 16.0
    jolted = evaluate(dict(fixed=arm(1.0), balanced=arm(1.6)), limit=1.5, budget=1e-9)
    assert not jolted["verdict"]["passed"]
    leaky = evaluate(dict(fixed=arm(1.0), balanced=arm(1.0, 2e-9)), limit=1.5, budget=1e-9)
    assert not leaky["verdict"]["passed"]


def test_short_segment_preserves_whole_step_duration(tmp_path):
    from fractions import Fraction
    from woof.hex.moving_run import segment_command
    from woof.hex.mpasphys.forecast_v842 import integral_duration
    case = {'start_time':'2025-01-01_00:00:00', 'physics_args':[]}
    member = dict(mesh='start', grid='g', static='s', init='i', dt_seconds=3.75)
    cmd = segment_command(case, member, tmp_path, 5/60, 2.5, init_source='gfs')
    duration = Fraction(cmd[cmd.index('--hours')+1])*3600
    assert integral_duration(duration, Fraction('3.75')) == 300


def test_the_fixed_region_command_starts_and_names_its_physics(tmp_path, monkeypatch, capsys):
    """``woof hex moving fixed`` reaches its forecast with the storm physics of its 3 km region, and prints the set."""
    from woof.hex import moving_door
    casedir = tmp_path / "case"
    casedir.mkdir()
    (casedir / "source-stage.json").write_text(json.dumps({"source": "hrrr"}))
    member = dict(name="start", mesh="start", grid="g", static="s", init="i", dt_seconds=15.0, mesh_rows="rows")
    (casedir / "start-case.json").write_text(json.dumps(member))
    from woof.hex import moving_members
    monkeypatch.setattr(moving_members, "read_stage", lambda path: {"source": "hrrr"})
    ran = []
    monkeypatch.setattr(moving_door.subprocess, "call", lambda cmd, **kw: ran.append(cmd) or 0)
    arguments = build_parser().parse_args([
        "moving", "fixed", "--case", str(_case(tmp_path)), "--casedir", str(casedir), "--member", "start",
        "--out", str(tmp_path / "out"), "--hours", "1"])
    assert moving_door._fixed(arguments) == 0
    assert "--physics-profile=hrrr-like-aerosol" in ran[0] and "--physics-mode=correct" in ran[0]
    assert "woof hex moving fixed: physics: convection_permitting" in capsys.readouterr().err


def test_follow_runs_the_four_steps_and_the_products_in_one_command(tmp_path, monkeypatch):
    """Following a storm took four commands and a hand-made case file (case, stage, prepare, run), where a region or a
    zoom globe runs from one. ``moving follow`` types them in order with their own defaults, and the same command
    continues a run that stopped."""
    from woof.hex import cli, moving_door, moving_members

    typed = []

    def hexcore_main(words):
        typed.append(words)
        if words[:2] == ["moving", "case"]:
            out = Path(words[words.index("--out") + 1])
            out.write_text(json.dumps({"storm": {"ibtracs_sid": "2024279N21265", "initial_center_deg": [22, -91]}}))
        if words[:2] == ["moving", "run"]:
            run = Path(words[words.index("--out") + 1])
            run.mkdir(parents=True, exist_ok=True)
            (run / "state.json").write_text("{}")
        return 0

    monkeypatch.setattr(cli, "main", hexcore_main)
    fetched = []
    def fetch(folder, subset, log):
        folder.mkdir(parents=True, exist_ok=True)
        fetched.append(subset)
        (folder / "ibtracs.last3years.list.v04r01.csv").write_text("SID\n")
        return folder / "ibtracs.last3years.list.v04r01.csv"
    monkeypatch.setattr(moving_members, "fetch_ibtracs", fetch)
    out = tmp_path / "milton"
    words = ["moving", "follow", "--storm", "2024279N21265", "--cycle", "2024-10-09T12", "--hours", "6",
             "--out", str(out), "--forecast-arg=--no-products"]
    arguments = build_parser().parse_args(words)
    assert moving_door._follow(arguments) == 0
    steps = [w[:2] for w in typed]
    assert steps == [["moving", "case"], ["moving", "stage"], ["moving", "prepare"], ["moving", "run"],
                     ["moving", "products"]]
    case_words = typed[0]
    assert case_words[case_words.index("--storm") + 1] == "2024279N21265" and fetched == ["last3years"]
    assert case_words[case_words.index("--best-track") + 1].endswith(".csv")
    assert "--best-track" in typed[1] and "--ibtracs-file" in typed[1]
    run = typed[3]
    assert run[run.index("--out") + 1] == str(out / "run") and run[run.index("--hours") + 1] == "6.0"
    assert "--forecast-arg=--no-products" in run and "--resume" not in run
    # The same command again: the case is kept, and the run continues.
    typed.clear()
    assert moving_door._follow(build_parser().parse_args(words)) == 0
    assert [w[:2] for w in typed] == steps[1:]
    assert "--resume" in typed[2]


def test_follow_gives_the_physics_it_is_asked_for_to_the_case(tmp_path, monkeypatch):
    """``moving follow --physics-suite hrrrv5`` prepared the start for the default suite (4 soil levels) and stopped at
    its first segment: the suite went to the run alone. The case holds it now, and the run does not hear it twice."""
    from woof.hex import cli, moving_door

    typed = []

    def hexcore_main(words):
        typed.append(words)
        if words[:2] == ["moving", "case"]:
            held = [w.split("=", 1)[1] for w in words if w.startswith("--physics-arg=")]
            Path(words[words.index("--out") + 1]).write_text(json.dumps({"storm": {}, "physics_args": held}))
        return 0

    monkeypatch.setattr(cli, "main", hexcore_main)
    words = ["moving", "follow", "--point", "35.5,-97.5", "--target", "low", "--cycle", "2026-12-19T12", "--hours", "2",
             "--out", str(tmp_path / "a"), "--physics-suite", "hrrrv5", "--convection", "off", "--dt", "20"]
    from woof.hex.option_spellings import own_words
    parser = build_parser()
    for again in (False, True):
        typed.clear()
        assert moving_door._follow(parser.parse_args(own_words(parser, words))) == 0
        run = next(w for w in typed if w[:2] == ["moving", "run"])
        assert not [w for w in run if w.startswith(("--forecast-arg=--physics", "--forecast-arg=--convection"))] and "--forecast-arg=--dt=20" in run
        case = [w for w in typed if w[:2] == ["moving", "case"]]
        assert not case if again else ("--physics-arg=--physics-suite=hrrrv5" in case[0]
                                       and "--physics-arg=--convection=off" in case[0])
    # A case an older version wrote holds no physics: the run still gets it.
    (tmp_path / "a" / "case.json").write_text(json.dumps({"storm": {}}))
    typed.clear()
    assert moving_door._follow(parser.parse_args(own_words(parser, words))) == 0
    assert "--forecast-arg=--physics-suite=hrrrv5" in next(w for w in typed if w[:2] == ["moving", "run"])
    assert moving_door.physics_words(["--physics-suite", "hrrrv5", "--dt", "20"]) == ["--physics-suite", "hrrrv5"]


def test_follow_takes_a_place_and_stops_at_a_failed_step(tmp_path, monkeypatch):
    from woof.hex import cli, moving_door

    typed = []

    def hexcore_main(words):
        typed.append(words)
        if words[:2] == ["moving", "case"]:
            Path(words[words.index("--out") + 1]).write_text(json.dumps({"storm": {}}))
        return 3 if words[:2] == ["moving", "prepare"] else 0

    monkeypatch.setattr(cli, "main", hexcore_main)
    arguments = build_parser().parse_args(["moving", "follow", "--point", "45.5,-30.25", "--target", "low",
                                           "--cycle", "2026-12-20T12", "--hours", "12", "--out", str(tmp_path / "o")])
    assert moving_door._follow(arguments) == 3
    assert [w[:2] for w in typed] == [["moving", "case"], ["moving", "stage"], ["moving", "prepare"]]
    assert typed[0][typed[0].index("--point") + 1] == "45.5,-30.25" and "--best-track" not in typed[1]
    from woof.hex.errors import MpasPortError
    with pytest.raises(MpasPortError):
        moving_door._follow(build_parser().parse_args(["moving", "follow", "--cycle", "2026-12-20T12", "--hours",
                                                       "6", "--out", str(tmp_path / "nothing")]))


@pytest.mark.parametrize('kind', ['corridor', 'zone-carry'])
def test_corridor_moves_on_the_default_physics_take_the_whole_domain_remap(tmp_path, monkeypatch, capsys, kind):
    """The controller read the physics route from the case's own words only, so a corridor case on the default
    physics (an MPAS suite the door adds at 3 km) took the zone carry and stopped at its first move: "zone carry
    ... is a named gap on the MPAS suite route". Its moves now take the whole-domain overlap remap, which carries the
    physics state; the members keep their corridor geometry."""
    from woof.hex.moving_run import Controller
    from woof.hex import moving_members

    case = _case(tmp_path)
    if kind == 'zone-carry':
        document = json.loads(case.read_text())
        document['mesh'].pop('corridor')
        case.write_text(json.dumps(document))
    monkeypatch.setattr(Controller, 'adopt_start_member', lambda self: 'start')
    monkeypatch.setattr(Controller, 'read_member', lambda *args: dict(mesh_rows='rows.json', status='ready'))
    monkeypatch.setattr(moving_members, 'read_stage', lambda path: dict(source='gfs'))
    argv = ['moving', 'run', '--case', str(case), '--casedir', str(tmp_path / 'case'),
            '--out', str(tmp_path / 'run'), '--hours', '6', *(['--zone-carry'] if kind == 'zone-carry' else [])]
    controller = Controller(build_parser().parse_args(argv))
    assert controller.stitch == (kind == 'corridor') and controller.a.zone_carry
    assert controller.a.whole_domain_remap and not controller.zone_transfer
    env = controller.segment_env(dict(mesh_rows='rows.json'), tmp_path / 'control', tmp_path / 'out.pkl',
                                 tmp_path / 'in.pkl', controller.operator_path('start', 'next'), 'source.nc')
    assert 'WOOF_HEX_MOVING_OPERATOR' in env and 'WOOF_HEX_MOVING_ZONE' not in env
    assert 'on an MPAS suite route: moves by the whole-domain overlap remap' in capsys.readouterr().out


def test_a_storm_following_run_on_arwen_physics_names_a_card_with_little_room():
    from woof.hex.moving_run import follow_room_line

    line = follow_room_line(11_496 * 2**20)
    assert "11.2 GB free" in line and "25 to 32 GB" in line and "\n" not in line
    assert follow_room_line(31_600 * 2**20) is not None                                      # one of four stopped on such a card
    assert follow_room_line(48_000 * 2**20) is None and follow_room_line(None) is None      # room for all seen; unread
