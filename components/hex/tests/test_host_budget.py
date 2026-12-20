"""The host-memory budget (first_look.ImportGate): one budget for the live draws' core and rest parts, the products pass
and the worker's retry, planned from measured peaks against the host's memory.

THE BREAKAGE THESE HOLD (run_8c4f9cfb1d59fcdc, hex zoom globe 3 km r 230 km on 48 km, 297,474 cells, 72 h, one RTX PRO
6000, 124.8 GiB host, woof hex 0.7.8, 18 Dec 2026): the windowed catalog measured at 116.5 GiB was admitted alone with
112.8 GiB available and killed; the core part's catalog ran outside the gate; the products pass ran 8 views side by
side; the host peaked at 124.47 GiB and thousands of maps were lost. Each test fails on woof hex 0.7.8. Linux (flock).
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from pathlib import Path

import pytest

fcntl = pytest.importorskip("fcntl")

from woof.hex import first_look, products_door, render_door  # noqa: E402

GiB = 1024 ** 3
HOST = int(124.8 * GiB)


@pytest.fixture(autouse=True)
def _own_holders(monkeypatch, tmp_path):
    # The budget's holders are host-wide by default (/dev/shm); each test has its own.
    monkeypatch.setenv("WOOF_HEX_HOST_BUDGET_DIR", str(tmp_path / "holders"))
    for name, share in (("BUDGET_TARGET", 0.70), ("BUDGET_HARD", 0.90), ("BUDGET_STOP", 0.95)):
        monkeypatch.setattr(first_look, name, share, raising=False)


def _never_sleep(_seconds):
    raise AssertionError("the step waited where it should have been admitted or refused at once")


def test_a_need_bigger_than_the_host_can_give_is_refused_by_name_never_admitted_alone(tmp_path):
    """The 18 Dec catalog: 116.5 GiB measured, 112.8 GiB available, nothing else held. 0.7.8 admitted it alone."""
    gate = first_look.ImportGate(tmp_path / "gate")
    gate.record("global/series:CATALOG", int(116.5 * GiB))
    said = []
    with pytest.raises(Exception) as refused:
        gate.admit("global/series:CATALOG", say=said.append, meminfo=lambda: (HOST, int(112.8 * GiB)),
                   sleep=_never_sleep)
    assert type(refused.value).__name__ == "StepRefused"
    words = str(refused.value)
    assert "global/series:CATALOG" in words and "116.5G" in words and "never starved" in words
    assert said and said[-1].startswith("HOST-BUDGET refused")
    assert not gate._holders()


def test_a_need_the_host_holds_only_once_the_forecast_ends_is_refused_after_the_grace(tmp_path):
    """92 GiB measured; the forecast holds 30 GiB outside the budget, so one step can have 82 GiB: refused, not run."""
    gate = first_look.ImportGate(tmp_path / "gate")
    gate.record("global/series:CATALOG", int(92.2 * GiB), frames=60)
    clock = iter(float(t) for t in range(0, 100, 5))
    with pytest.raises(first_look.StepRefused, match="in use outside the budget"):
        gate.admit("global/series:CATALOG", frames=60, say=lambda text: None,
                   meminfo=lambda: (HOST, HOST - 30 * GiB), sleep=lambda s: None, clock=lambda: next(clock))


def test_a_measured_step_runs_alone_up_to_the_hard_line_and_beside_others_only_under_the_target(tmp_path):
    gate = first_look.ImportGate(tmp_path / "gate")
    gate.record("global:CATALOG", 40 * GiB)
    # 100 GiB available: under the target line (70 %) there is 62.6 GiB of room, so 40 GiB starts at once.
    first = gate.admit("global:CATALOG", say=lambda text: None, meminfo=lambda: (HOST, 100 * GiB),
                       sleep=_never_sleep)
    assert first[2] == 40 * GiB
    # A second 40 GiB beside it: the first may still grow by its whole need (its pid is this one, resident about
    # nothing of it), so it waits; the wait ends when the first lets go.
    waits = []

    def release_then_poll(_seconds):
        waits.append(1)
        first_look.ImportGate.release(first)

    second = gate.admit("global:CATALOG", say=lambda text: None, meminfo=lambda: (HOST, 100 * GiB),
                        sleep=release_then_poll)
    assert waits == [1]
    first_look.ImportGate.release(second)
    # 80 GiB measured, nothing beside: over the target room (62.6) but under the hard line (87.5): runs alone.
    gate.record("refined-context:CATALOG", 80 * GiB)
    alone = gate.admit("refined-context:CATALOG", say=lambda text: None, meminfo=lambda: (HOST, 100 * GiB),
                       sleep=_never_sleep)
    first_look.ImportGate.release(alone)


def test_a_doubling_step_is_planned_at_its_growth_not_its_last_peak():
    """The global windowed catalog's peaks in the 18 Dec run: 0.7 GiB flat to 45 frames, then about doubling a frame."""
    points = {44: int(0.7 * GiB), 45: int(0.7 * GiB), 46: int(0.9 * GiB), 47: int(1.5 * GiB), 48: int(2.9 * GiB),
              49: int(5.6 * GiB), 50: int(10.9 * GiB), 51: int(21.2 * GiB)}
    need, why = first_look.predicted_need(points, 52, HOST)
    assert 40 * GiB < need < 43 * GiB and "growing" in why
    # a flat step stays flat; a count already measured is its own; fewer frames never below a measured smaller count
    flat = {n: GiB for n in range(2, 30)}
    assert first_look.predicted_need(flat, 30)[0] == pytest.approx(GiB, rel=0.01)
    assert first_look.predicted_need(points, 49)[0] == int(5.6 * GiB)
    assert first_look.predicted_need({}, 5) == (None, "not measured yet")
    # far beyond the last measurement: the line through the last two, past the whole host (capped at four hosts)
    far, _ = first_look.predicted_need(points, 73, HOST)
    assert HOST < far <= 4 * HOST


def test_a_step_that_jumped_once_or_stays_flat_is_held_at_its_peak_not_extrapolated():
    """The 18 Dec run's context windowed catalog went from 4.5 to 12.4 GiB at one hour and stayed there; a cyclone
    view's catalog from 0.1 to 12 GiB when its storm was named. Extrapolating one jump would refuse every later hour's
    maps."""
    jumped = {n: int(4.5 * GiB) for n in range(20, 26)}
    jumped[26] = int(12.4 * GiB)
    assert first_look.predicted_need(jumped, 27, HOST)[0] == int(12.4 * GiB)
    assert first_look.predicted_need({10: int(0.1 * GiB), 11: 12 * GiB}, 73, HOST)[0] == 12 * GiB
    # two growth steps in a row are growth
    assert first_look.predicted_need({10: GiB, 11: 2 * GiB, 12: 4 * GiB}, 13, HOST)[0] == 8 * GiB


def test_the_core_parts_catalog_is_held_by_the_budget_first_in_line(monkeypatch):
    """0.7.8 never held the core: 0 IMPORT-GATE lines in every core part, killed from f057."""
    command = ["rw_wrfbatch", "--list-products", "/r/products.live-scratch-119/render-refined-core-windowed/store-series",
               "/r/cache/refined-core/k/h0/wrfout_d01_2026-12-17_18_00_00",
               "/r/cache/refined-core/k/h1/wrfout_d01_2026-12-17_19_00_00"]
    assert first_look.gated_view(command) == "refined-core"
    assert first_look.step_kind(command, "CATALOG") == ("refined-core/series:CATALOG", 0, 2)
    assert first_look.step_kind(["rw_mpas_convert", "--history", "a.nc", "b.nc", "c.nc", "--out-dir",
                                 "/r/render-global-rest/frames"], "CONVERT") == ("global:CONVERT", 1, 3)
    held = []
    monkeypatch.setenv("WOOF_HEX_IMPORT_GATE", "/r/gate")
    monkeypatch.setattr(first_look, "run_gated", lambda command, **kw: held.append(kw["log_prefix"]) or "ran")
    assert render_door._run(command, log_prefix="CATALOG") == "ran"
    assert held == ["CATALOG"]


def test_a_core_step_waiting_goes_before_the_other_views(tmp_path):
    gate = first_look.ImportGate(tmp_path / "gate")
    waiter = gate.holders / "wait-core"
    marker = open(waiter, "a+")
    fcntl.flock(marker, fcntl.LOCK_EX)
    marker.write(json.dumps({"rank": 0, "since": 0.0}))
    marker.flush()
    polls = []

    def core_admitted(_seconds):
        polls.append(1)
        marker.close()   # the core step got its slot and stopped waiting

    slot = gate.admit("global:RENDER", rank=1, say=lambda text: None, meminfo=lambda: (HOST, 100 * GiB),
                      sleep=core_admitted)
    assert polls == [1]
    first_look.ImportGate.release(slot)


def test_a_step_that_outgrows_its_need_with_the_host_nearly_out_is_stopped_by_name(monkeypatch, tmp_path):
    monkeypatch.setattr(first_look, "_meminfo", lambda: (HOST, 2 * GiB))
    monkeypatch.setattr(first_look, "_rss", lambda pid: 60 * GiB)
    gate = first_look.ImportGate(tmp_path / "gate")
    command = [sys.executable, "-c", "import time; time.sleep(60)", "/r/render-global/raw-000/x"]
    with pytest.raises(first_look.StepRefused, match="HOST-BUDGET stopped global:RENDER"):
        first_look.run_gated(command, gate_dir=tmp_path / "gate", log_prefix="RENDER")
    assert not gate._holders()



def test_a_steps_peak_is_measured_exactly_even_when_it_ends_at_once(tmp_path):
    """0.7.8 sampled VmHWM every 0.5 s: a step that ended sooner was never measured (the cyclone views' catalogs stayed at
    the 12 GiB default every hour of the 18 Dec run) and growth in a step's last half second was missed."""
    command = [sys.executable, "-c", "b = b'x' * (300 * 1024 * 1024)", "/r/render-global/raw-000/x"]
    result = first_look.run_gated(command, gate_dir=tmp_path / "gate", log_prefix="RENDER")
    assert result.returncode == 0 and result.stdout == "" and result.stderr == ""
    assert first_look.ImportGate(tmp_path / "gate").points("global:RENDER")[1] > 300 * 1024 ** 2

def test_a_conversion_too_big_for_one_call_is_split_into_calls_of_fewer_frames(monkeypatch, tmp_path):
    gate_dir = tmp_path / "gate"
    gate = first_look.ImportGate(gate_dir)
    # measured: 8 GiB at 1 frame, 18 at 5 and 30 at 9 (growing with its frames); 17 frames would need more than the
    # 50 GiB one step can have (90 % of 64 GiB, less 7.6 GiB in use), 9 fit
    gate.record("global:CONVERT", 8 * GiB, frames=1)
    gate.record("global:CONVERT", 18 * GiB, frames=5)
    gate.record("global:CONVERT", 30 * GiB, frames=9)
    monkeypatch.setattr(first_look, "_meminfo", lambda: (64 * GiB, int(56.4 * GiB)))
    monkeypatch.setenv("WOOF_HEX_IMPORT_GATE", str(gate_dir))
    calls = []

    class Result:
        returncode, stdout, stderr = 0, "", ""

    def fake_run(command, *, log_prefix, env=None):
        command = [str(c) for c in command]
        histories = command[command.index("--history") + 1:command.index("--mesh")]
        calls.append(histories)
        out = Path(command[command.index("--out-dir") + 1])
        frames = [{"output": str(out / f"wrfout_{Path(h).stem}")} for h in histories]
        Path(command[command.index("--json") + 1]).write_text(json.dumps({"grid_label": "g", "frames": frames}))
        return Result()

    monkeypatch.setattr(render_door, "_run", fake_run)
    histories = [tmp_path / f"history.{k:02d}.nc" for k in range(17)]
    report, _ = render_door.convert_frames(
        Path("rw_mpas_convert"), histories=histories, mesh=tmp_path / "m.nc",
        scratch=tmp_path / "s" / "render-global", window="global-mesh", field_set="full",
        simulation_start=None, nc_format="cdf5")
    assert [len(c) for c in calls] == [9, 8]
    assert [Path(f["output"]).name for f in report["frames"]] == [f"wrfout_history.{k:02d}" for k in range(17)]
    assert report["grid_label"] == "g"


def test_products_pass_concurrency_follows_the_budget_not_the_jobs_flag(tmp_path):
    """0.7.8: views side by side=8 from --jobs 8 whatever the host held."""
    gate_dir = tmp_path / "gate"
    histories = []
    for k in range(3):
        path = tmp_path / f"history.{k}.nc"
        with open(path, "wb") as stream:
            stream.truncate(2 * GiB)   # a 2 GiB history (sparse): 16 GiB a frame in flight
        histories.append(path)
    gate = first_look.ImportGate(gate_dir)
    gate.record("tropical-cyclone-3:CONVERT", int(18.4 * GiB))
    gate.record("global:CATALOG", int(5.3 * GiB))
    gate.record("global/series:CATALOG", int(116.5 * GiB), frames=73)   # refused, never planned on
    views, frames, renderers, words = products_door.budget_plan(
        histories, 8, gate_dir, meminfo=lambda: (HOST, int(119.5 * GiB)), cpus=16)
    # 87.4 GiB under the 70 % line less 5.3 GiB in use: 82 GiB, at 18.4 GiB a step
    assert (views, renderers) == (4, 4) and frames == 1
    assert "--jobs 8 the ceiling" in words
    # a host already holding most of its memory: one view at a time
    assert products_door.budget_plan(histories, 8, gate_dir, meminfo=lambda: (HOST, 40 * GiB), cpus=16)[:3] == (1, 1, 1)
    # a wide host: the ceiling holds
    assert products_door.budget_plan(histories, 8, gate_dir, meminfo=lambda: (2048 * GiB, 2000 * GiB),
                                     cpus=192)[0] == 8


def test_the_products_pass_runs_its_steps_under_the_runs_budget(monkeypatch, tmp_path):
    """The products pass (and the worker's retry, the same command) holds its steps at the run's budget, the gate folder
    its live draws measured into; a live draw keeps the first look's own setting."""
    monkeypatch.setattr(first_look, "BUDGET_ON", True)
    monkeypatch.delenv("WOOF_HEX_IMPORT_GATE", raising=False)
    monkeypatch.delenv("WOOF_HEX_LIVE_DRAW", raising=False)
    seen = {}

    def inner(args):
        seen["gate"] = __import__("os").environ.get("WOOF_HEX_IMPORT_GATE")
        return 0

    monkeypatch.setattr(products_door, "_run_products", inner)
    args = argparse.Namespace(out=str(tmp_path / "run" / "products"), forecast=None, forecast_dir=None, ensemble=None)
    assert products_door.run_products(args) == 0
    assert seen["gate"] == str(tmp_path / "run" / "products.import-gate")
    assert "WOOF_HEX_IMPORT_GATE" not in __import__("os").environ
    # a live draw keeps the first look's own choice
    monkeypatch.setenv("WOOF_HEX_LIVE_DRAW", "1")
    products_door.run_products(args)
    assert seen["gate"] is None
