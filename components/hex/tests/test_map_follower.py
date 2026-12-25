"""A plain forecast draws each hour's maps as it is written, then the whole-run maps once it has ended.

THE BREAKAGE THIS PREVENTS (0.7.13, a 60 km globe, 2 h, warm caches, 21 Dec 2026): ``woof hex forecast`` drew its maps
only in a product process started after the last hour, so the first map came at 152.2 s, after the whole forecast
(103.8 s) and 68 s after the first history file (84.4 s); a 24 h run drew no map before its 24th hour.
"""
import json
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof.hex import forecast_door, map_follower


class _Look:
    """FirstLook's surface: started before the forecast ends, finished after it."""
    made: list = []

    def __init__(self, forecast, **kwargs):
        self.forecast, self.kwargs, self.events = Path(forecast), kwargs, []
        _Look.made.append(self)

    def start(self):
        self.events.append("start")

    def finish(self, timeout=None):
        self.events.append("finish")
        return {"status": "done"}

    def receipt(self):
        path = self.forecast / map_follower.LIVE_RECEIPT
        path.write_text("{}", encoding="utf-8")
        return path


def _short_forecast():
    """A forecast process that ends by itself; reaped at once, as the forecast's own parent reaps the real one (the
    follower is the forecast's child, never its parent)."""
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.4)"])
    threading.Thread(target=child.wait, daemon=True).start()
    return child


def test_the_follower_draws_while_the_forecast_runs_then_the_whole_run_pass(tmp_path):
    out = tmp_path / "forecast"
    out.mkdir()
    command = ["woof hex", "products", "--forecast", str(out)]
    # the stand-in forecast leaves the whole-run command after its last hour, as run_default_products does
    forecast = subprocess.Popen([sys.executable, "-c", "import json, sys, time; time.sleep(0.4); "
                                 "open(sys.argv[1], 'w').write(json.dumps({'command': sys.argv[2:]}))",
                                 str(out / map_follower.COMMAND_FILE), *command])
    threading.Thread(target=forecast.wait, daemon=True).start()
    ran = []

    def run(command, *, case, receipt, log):
        assert _Look.made[-1].events == ["start", "finish"], "the first look ends before the whole-run pass"
        ran.append((command, case, receipt, log))
        return 0

    _Look.made.clear()
    rc = map_follower.follow(forecast=out, grid="g.nc", init="i.nc", start="2025-05-05_00:00:00", case="x1-2025050500",
                             pid=forecast.pid, extra=["--model-label", "m"], poll=0.05, look_class=_Look, run=run)
    forecast.wait()
    look = _Look.made[-1]
    assert rc == 0 and look.events == ["start", "finish"]
    assert look.kwargs["out"] == out / "products" and look.kwargs["case"] == "x1-2025050500"
    assert look.kwargs["receipt"] == out / "live-frames.json" and look.kwargs["extra"] == ["--model-label", "m"]
    assert ran == [(command, "x1-2025050500", out / "live-frames.json", out / "products.log")]


def test_a_forecast_that_leaves_no_command_ends_the_follower_after_the_first_look(tmp_path):
    forecast = _short_forecast()
    _Look.made.clear()
    rc = map_follower.follow(forecast=tmp_path, grid="g", init="i", start="s", case="c", pid=forecast.pid, poll=0.05,
                             look_class=_Look, run=lambda *a, **k: pytest.fail("no command, no pass"))
    forecast.wait()
    assert rc == 0 and _Look.made[-1].events == ["start", "finish"]


def test_the_whole_run_pass_starts_once_the_last_hour_is_on_disk(tmp_path):
    """The forecast leaves its command after its last hour; the pass does not wait for the process to finish ending."""
    forecast = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        (tmp_path / map_follower.COMMAND_FILE).write_text(json.dumps({"command": ["woof hex", "products"]}),
                                                          encoding="utf-8")
        ran = []
        rc = map_follower.follow(forecast=tmp_path, grid="g", init="i", start="s", case="c", pid=forecast.pid,
                                 poll=0.05, look_class=_Look,
                                 run=lambda command, **k: ran.append(forecast.poll()) or 0)
        assert rc == 0 and ran == [None]
    finally:
        forecast.kill()
        forecast.wait()


def test_a_first_look_that_fails_leaves_every_hour_to_the_whole_run_pass(tmp_path):
    class _Broken(_Look):
        def start(self):
            raise RuntimeError("no renderer")

    (tmp_path / map_follower.COMMAND_FILE).write_text(json.dumps({"command": ["woof hex", "products"]}),
                                                      encoding="utf-8")
    forecast = _short_forecast()
    ran = []
    assert map_follower.follow(forecast=tmp_path, grid="g", init="i", start="s", case="c", pid=forecast.pid,
                               poll=0.05, look_class=_Broken, run=lambda command, **k: ran.append(k) or 0) == 0
    forecast.wait()
    assert ran and ran[0]["receipt"] is None


def test_the_whole_run_pass_goes_into_the_first_looks_case_and_skips_its_hours(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(map_follower.subprocess, "run",
                        lambda argv, **kwargs: seen.update(argv=argv) or SimpleNamespace(returncode=0))
    receipt = tmp_path / "live-frames.json"
    receipt.write_text("{}", encoding="utf-8")
    assert map_follower.full_pass(["woof hex", "products", "--forecast", "F"], case="C", receipt=receipt,
                                  log=tmp_path / "products.log") == 0
    assert seen["argv"][1:] == ["-m", "woof.hex.cli", "products", "--forecast", "F", "--case", "C",
                                "--live-frames", str(receipt)]


def test_the_product_stage_leaves_its_command_to_a_live_follower(tmp_path, monkeypatch):
    out = tmp_path / "forecast"
    out.mkdir()
    command = ["woof hex", "products", "--forecast", str(out)]
    monkeypatch.setattr(forecast_door, "products_command_for_this_install", lambda *a, **k: list(command))
    monkeypatch.setattr(forecast_door, "start_detached_products",
                        lambda *a, **k: pytest.fail("the follower draws the whole-run maps"))
    monkeypatch.setitem(forecast_door._MAP_FOLLOWERS, out.resolve(), SimpleNamespace(pid=4242, poll=lambda: None))
    request = SimpleNamespace(out=out, grid=Path("g.nc"), init=Path("i.nc"), start_time="2025-05-05_00:00:00")
    arguments = SimpleNamespace(store=True, products_detached=True)
    assert forecast_door.run_default_products(request, [], arguments) == 0
    assert json.loads((out / map_follower.COMMAND_FILE).read_text())["command"] == command


def test_without_a_live_follower_the_product_stage_starts_after_the_forecast(tmp_path, monkeypatch):
    out = tmp_path / "forecast"
    out.mkdir()
    monkeypatch.setattr(forecast_door, "products_command_for_this_install", lambda *a, **k: ["woof hex", "products"])
    started = []
    monkeypatch.setattr(forecast_door, "start_detached_products", lambda *a, **k: started.append(a) or 0)
    request = SimpleNamespace(out=out, grid=Path("g.nc"), init=Path("i.nc"), start_time="s")
    assert forecast_door.run_default_products(request, [], SimpleNamespace(store=True, products_detached=True)) == 0
    assert started and not (out / map_follower.COMMAND_FILE).exists()


@pytest.mark.parametrize("change", [dict(no_products=True), dict(preflight=True), dict(products_detached=False)])
def test_no_follower_where_the_run_draws_no_maps_after_it(tmp_path, monkeypatch, change):
    real = subprocess.Popen
    monkeypatch.setattr(subprocess, "Popen", lambda command, *a, **k: pytest.fail("no follower")
                        if list(command)[1:3] == ["-m", "woof.hex.map_follower"] else real(command, *a, **k))
    arguments = SimpleNamespace(**{"no_products": False, "preflight": False, "products_detached": True, **change})
    assert forecast_door.start_map_follower(arguments, out=tmp_path, mesh=Path("g.nc"), init=Path("i.nc"),
                                            start="2025-05-05_00:00:00", case=None) is None
    assert forecast_door.start_map_follower(SimpleNamespace(no_products=False, preflight=False, products_detached=True),
                                            out=tmp_path, mesh=Path("g.nc"), init=Path("i.nc"), start=None,
                                            case=None) is None


def test_the_follower_starts_with_the_runs_case_and_no_card(tmp_path, monkeypatch):
    launched = {}

    class _Child:
        pid = 4242

        def poll(self):
            return None

    real = subprocess.Popen

    def popen(command, *args, **kwargs):
        if list(command)[1:3] != ["-m", "woof.hex.map_follower"]:
            return real(command, *args, **kwargs)  # the drawing programs' own checks
        launched.update(command=command, env=kwargs["env"])
        return _Child()

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.delenv("WOOF_HEX_RW_MOVING", raising=False)
    arguments = SimpleNamespace(no_products=False, preflight=False, products_detached=True, store=False)
    try:
        assert forecast_door.start_map_follower(arguments, out=tmp_path, mesh=tmp_path / "x1.163842.grid.nc",
                                                init=tmp_path / "init.nc", start="2025-05-05_00:00:00",
                                                case=None) == 4242
        command = launched["command"]
        assert command[1:3] == ["-m", "woof.hex.map_follower"]
        assert command[command.index("--case") + 1] == "x1.163842-2025050500"
        assert "--no-store" in json.loads(command[command.index("--extra") + 1])
        assert launched["env"].get("CUDA_VISIBLE_DEVICES") == ""
    finally:
        forecast_door._MAP_FOLLOWERS.pop(tmp_path.resolve(), None)
