"""Continue: a forecast that stopped goes on from its last checkpoint, from the page and from the terminal.

The defect: a stopped, failed or lost forecast offered no way on but a restart
line typed by hand with the prepared inputs, the WPS namelist and the bound
configuration it was made from.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from woof import go_handoff, runplan
from woof.gui import resume, runs
from test_branch_from_go_run import _checkpoint, _sha, go_run  # noqa: F401 - go_run is a fixture
from test_gui_server import FakeRunner, make_run, manifest_of, dead_pid, request
from woof.gui.server import build_server, serve_in_thread

MAPVIEWER = Path(resume.__file__).parent / "static" / "js" / "mapviewer.js"


@pytest.fixture()
def page(go_run, monkeypatch):  # noqa: F811
    """The page on the folder that holds a go run which died with its computer."""

    folder = go_run["folder"]
    (folder / runs.MANIFEST).write_text(json.dumps(manifest_of(dead_pid())), encoding="utf-8")
    runner = FakeRunner()
    server = build_server(folder.parent, port=0, runner=runner, token="t" * 43)
    serve_in_thread(server)
    yield server, runner, go_run
    server.shutdown()
    server.server_close()


def test_a_run_that_lost_its_computer_offers_its_last_checkpoint_and_goes_on_from_it(page):
    server, runner, made = page
    run = made["folder"].name
    response, body = request(server, "GET", f"/api/runs/{run}")
    assert response.status == 200 and body["status"]["state"] == "stale"
    assert body["continue"] == {"at": "2024-05-07T01:00:00Z"}

    before = sorted(path.name for path in made["folder"].iterdir())
    response, body = request(server, "POST", f"/api/runs/{run}/continue", body={})
    assert response.status == 200, body
    assert body["run"] == resume.continued_name(run, lambda name: False)
    plan = json.loads((server.root / body["run"] / runs.PLAN).read_text(encoding="utf-8"))
    assert plan["schema"] == runplan.PLAN_SCHEMA and plan["route"] == "prepared"
    options = plan["run_options"]
    assert options["restart"] == str(made["run"] / "gpuwmrst_d01_2024-05-07_01_00_00.npz")
    assert options["prepared_root"] == str(made["bundle"]) and options["wps_namelist"] == str(made["wps"])
    assert _sha(options.get("bound_config") or plan["config"]["path"]) == _sha(made["generated"])
    assert plan["output_root"] == str(server.root / body["run"])
    assert runner.launched[-1][-2:] == ["run-plan", str(server.root / body["run"] / runs.PLAN)]
    assert sorted(path.name for path in made["folder"].iterdir()) == before


def test_a_checkpoint_at_the_forecasts_end_offers_nothing(page):
    server, _, made = page
    stop = made["stop"]
    end = f"gpuwmrst_d01_2024-05-07_{int(stop // 3600):02d}_{int(stop % 3600 // 60):02d}_00.npz"
    _checkpoint(made["run"] / end, {"elapsed_seconds": stop, "config": {"run_seconds": stop}})
    info = dict(runs.status(made["folder"]), start_time="2024-05-07 00:00 UTC", run_seconds=stop)
    assert resume.offer(made["folder"], info) is None


def test_a_run_with_no_checkpoint_offers_nothing_and_says_so_when_asked(page):
    server, runner, _ = page
    make_run(server.root, "early", pid=dead_pid())
    response, body = request(server, "GET", "/api/runs/early")
    assert response.status == 200 and body["continue"] is None
    response, body = request(server, "POST", "/api/runs/early/continue", body={})
    assert response.status == 409 and "no checkpoint" in body["message"] and body["fix"]
    assert not runner.launched and not (server.root / "early-continued").exists()


def test_the_continued_name_never_piles_up_and_never_takes_a_folder():
    assert resume.continued_name("storm", lambda name: False) == "storm-continued"
    assert resume.continued_name("storm-continued", {"storm-continued"}.__contains__) == "storm-continued-2"
    assert len(resume.continued_name("s" * 64, {"s" * 50 + "-continued"}.__contains__)) <= 64


def test_the_engine_starts_in_the_folder_the_page_made_and_still_refuses_an_earlier_runs(page):
    server, _, made = page
    run = made["folder"].name
    _, body = request(server, "POST", f"/api/runs/{run}/continue", body={})
    output = server.root / body["run"]
    # The stand-in runner writes the engine's manifest at launch; the real engine starts without one.
    (output / "run-manifest.json").unlink()
    plan = runplan.load_plan(output / runs.PLAN)
    runplan._validate_prepared_output(plan, require_empty=True)
    (output / "wrfout_d01").write_bytes(b"earlier")
    with pytest.raises(runplan.PlanError):
        runplan._validate_prepared_output(plan, require_empty=True)


def test_the_terminal_prints_the_line_that_goes_on(go_run):  # noqa: F811
    line = go_handoff.continue_line(go_run["config"], go_run["folder"])
    assert line == (f"go: this forecast can go on from its checkpoint at 2024-05-07 01:00 UTC: "
                    f"woof resume {str(go_run['config'])} --outdir {go_run['folder']}")
    for path in go_run["run"].iterdir():
        path.unlink()
    assert go_handoff.continue_line(go_run["config"], go_run["folder"]) is None


def test_the_map_shows_the_button_with_the_time_it_goes_on_from():
    script = MAPVIEWER.read_text(encoding="utf-8")
    words = json.loads((MAPVIEWER.parents[2] / "copy" / "screens.json").read_text(encoding="utf-8"))["mapviewer"]
    assert words["continue_run"] == "Continue" and "{time}" in words["can_continue"]
    assert re.search(r"continueBtn\.addEventListener\(\"click\"", script)
    assert "/continue`" in script
