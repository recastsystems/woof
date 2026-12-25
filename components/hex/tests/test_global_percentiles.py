"""``global --members --ensemble-percentiles`` draws the ensemble's maps, and no flag ``global`` and ``global-cycle`` share is
accepted and never read.

Before this (hex 0.7.8 release check, 16 Dec 2026) the flag was taken, its help promised the maps, and the run ended rc 0
without them or a word; ``global-cycle`` dropped twenty-two of the flags it takes. CPU only: the door commands are
answered by stand-ins."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pytest

from woof.hex import global_cycle, global_door, global_ensemble

from test_global_ensemble import _Status, _plan


class Status(_Status):
    def skip(self, name, reason):
        self.notes.append(f"{name} skipped: {reason}")


def _saved(root, value):
    rows = []
    for m in value["members"]:
        forecast = root / "ensemble/g01" / m["run_id"]
        forecast.mkdir(parents=True)
        (forecast / "history.2026-10-16_00.00.00.nc").write_text("a frame")
        rows.append({**m, "forecast": str(forecast), "group": "g01", "card": "0", "forecast_returncode": 0})
    (root / "ensemble.json").write_text(json.dumps({"source": value["source"], "cycle": value["cycle"],
                                                    "row": value["row"]["id"], "members": rows}))


@pytest.fixture
def doors(monkeypatch):
    """The members' own doors answer rc 0; the ensemble-maps command is recorded and answered by ``answer``."""
    monkeypatch.setattr(global_ensemble, "_FAULT_PLAN", None)
    monkeypatch.setattr(global_door, "_run_door", lambda argv, env: 0)
    seen = argparse.Namespace(calls=[], rc=0, percentiles="drawn", env=[])

    def cli(argv, log, env):
        seen.calls.append(list(argv)); seen.env.append(dict(env))
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("woof hex: products: the card is gone\n" if seen.rc else "ENSEMBLE drawn\n")
        if not seen.rc:
            out = Path(argv[2]) / "ensemble-products"
            (out / "d01").mkdir(parents=True)
            (out / "d01" / "ensemble-manifest.json").write_text("{}")
            (out / "ensemble-products.json").write_text(json.dumps({"percentiles": seen.percentiles}))
        return seen.rc

    monkeypatch.setattr(global_ensemble, "_cli", cli)
    return seen


def _flagged(tmp_path, *more, members="1-5"):
    value, args = _plan(tmp_path, source="gefs", members=members)
    args.ensemble_percentiles = True
    for key, item in more:
        setattr(args, key, item)
    return value, args


def test_a_plain_ensemble_ends_with_its_own_maps(tmp_path, doors, capsys):
    """It ended with each member's maps and no mean, spread or chance map, and named no second command."""
    value, args = _plan(tmp_path, source="gefs", members="1-5")
    _saved(tmp_path, value)
    doors.percentiles = None
    assert _door(tmp_path, None, args) == 0
    assert doors.calls == [["products", "--ensemble", str(tmp_path)]]
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last == f"[global] ensemble maps in {tmp_path / 'ensemble-products'}"
    assert json.loads((tmp_path / "ensemble.json").read_text())["stages"]["ensemble-products"]["returncode"] == 0
    # The same forecasts again keep the maps they have.
    again = global_ensemble.run_ensemble(value, args, ["products"], Status(), {})
    assert len(doors.calls) == 1 and again["stages"]["ensemble-products"]["skipped"] is True


@pytest.mark.parametrize("members,skip,stages", [("1-5", ["ensemble-products"], ["products"]), ("3", [], ["products"]),
                                                 ("1-5", [], ["export"])])
def test_the_ensemble_maps_are_left_out_when_asked_and_when_there_is_nothing_to_compare(tmp_path, doors, members, skip,
                                                                                        stages):
    value, args = _plan(tmp_path, source="gefs", members=members)
    args.skip = skip
    _saved(tmp_path, value)
    record = global_ensemble.run_ensemble(value, args, stages, Status(), {})
    assert doors.calls == [] and set(record["stages"]) == set(stages)
    assert not (tmp_path / "ensemble-products").exists()


def test_one_member_left_of_five_draws_no_ensemble_maps_and_says_so(tmp_path, doors):
    value, args = _plan(tmp_path, source="gefs", members="1-5")
    _saved(tmp_path, value)
    for member in value["members"][1:]:
        member["missing"] = {"stage": "forecast", "reason": "the card is gone"}
    row = global_ensemble.run_ensemble(value, args, ["products"], Status(), {})["stages"]["ensemble-products"]
    assert doors.calls == [] and row["returncode"] == 0 and "1 of 5 members has a forecast" in row["reason"]


def test_the_flag_draws_the_ensemble_after_the_members(tmp_path, doors):
    value, args = _flagged(tmp_path)
    _saved(tmp_path, value)
    record = global_ensemble.run_ensemble(value, args, ["products"], Status(), {})
    assert doors.calls == [["products", "--ensemble", str(tmp_path), "--ensemble-percentiles"]]
    row = json.loads((tmp_path / "ensemble.json").read_text())["stages"]["ensemble-products"]
    assert row == record["stages"]["ensemble-products"]
    assert row["returncode"] == 0 and row["percentiles"] == "drawn" and row["manifest"].endswith("ensemble-manifest.json")


def test_maps_of_the_same_forecasts_are_kept_and_older_ones_set_aside(tmp_path, doors):
    value, args = _flagged(tmp_path)
    _saved(tmp_path, value)
    global_ensemble.run_ensemble(value, args, ["products"], Status(), {})
    again = global_ensemble.run_ensemble(value, args, ["products"], Status(), {})
    assert len(doors.calls) == 1 and again["stages"]["ensemble-products"]["skipped"] is True
    forecast = tmp_path / "ensemble/g01/mem003"
    later = (tmp_path / "ensemble-products/ensemble-products.json").stat().st_mtime + 60
    os.utime(forecast, (later, later))
    third = global_ensemble.run_ensemble(value, args, ["products"], Status(), {})["stages"]["ensemble-products"]
    assert len(doors.calls) == 2 and Path(third["set_aside"]).is_dir()


def _door(tmp_path, monkeypatch, args):
    """run_global over saved forecasts: the products stage and the ensemble maps, with the rest answered or skipped."""
    args.stage = "products"
    return global_door.run_global(args)


def test_a_failed_maps_step_keeps_the_forecasts_and_is_the_last_line_and_the_exit_code(tmp_path, doors, monkeypatch, capsys):
    value, args = _flagged(tmp_path)
    _saved(tmp_path, value)
    doors.rc = 3
    assert _door(tmp_path, monkeypatch, args) == 3
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert "the ensemble maps failed" in last and "the card is gone" in last and "are kept" in last
    receipt = json.loads((tmp_path / "global-receipt.json").read_text())
    assert receipt["failed"].startswith("the ensemble maps failed") and receipt["stages"]["products"]
    assert len(list(tmp_path.glob("ensemble/g01/mem*/history*.nc"))) == 5
    assert json.loads((tmp_path / "status.json").read_text())["state"] == "failed"


def test_a_drawn_ensemble_is_the_last_line_with_what_became_of_the_percentiles(tmp_path, doors, monkeypatch, capsys):
    value, args = _flagged(tmp_path)
    _saved(tmp_path, value)
    doors.percentiles = "asked, but not drawn: a reason"
    assert _door(tmp_path, monkeypatch, args) == 0
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert str(tmp_path / "ensemble-products") in last and last.endswith("percentiles asked, but not drawn: a reason")


@pytest.mark.parametrize("members,levels,words", [
    ("1-4", True, "need at least 5 members, and this ensemble has 4"),
    ("1-5", False, "need woof 3.0.16 or later")])
def test_what_stops_the_percentiles_is_said_before_a_member_runs(tmp_path, doors, monkeypatch, capsys, members, levels, words):
    from woof.ensemble import batch_products

    if levels:
        monkeypatch.setattr(batch_products, "with_percentiles", lambda requests, levels=(): requests, raising=False)
        monkeypatch.setattr(batch_products, "PERCENTILE_MIN_MEMBERS", 5, raising=False)
    else:
        monkeypatch.delattr(batch_products, "with_percentiles", raising=False)
    value, args = _flagged(tmp_path, members=members)
    _saved(tmp_path, value)
    before = {}
    ran = global_ensemble.run_ensemble

    def run(*a, **k):
        before["said"] = capsys.readouterr().out
        return ran(*a, **k)

    monkeypatch.setattr(global_ensemble, "run_ensemble", run)
    assert _door(tmp_path, monkeypatch, args) == 0
    assert words in before["said"] and "without percentiles" in before["said"]


@pytest.fixture
def nothing_starts(monkeypatch):
    """A door that does not refuse fails its test here, before it plans, waits for a cycle or starts a run."""
    def started(*a, **k):
        raise AssertionError("the door went on without refusing")

    monkeypatch.setattr(global_door, "plan", started)
    monkeypatch.setattr(global_cycle, "resolve_cycle_argument", started)
    monkeypatch.setattr(global_cycle, "Driver", started)


def test_the_reason_given_is_the_doors_last_word_not_a_note_that_looks_like_one():
    """The five lines of the run that showed it, shortened."""
    log = """[pbl-cadence] surface/PBL every step (welded)
woof hex: prep cache skipped rust-topology-errors: 333951193088 bytes free, 393570960999 needed to keep the reserve
woof hex: prep cache skipped mesh-snapshot: 333948243968 bytes free, 393669637735 needed to keep the reserve
woof hex: init carries a partial model species row: present ['nc'], missing ['qi', 'qs']
"""
    assert global_ensemble.failure_reason(log).startswith("woof hex: init carries a partial model species row")
    assert global_ensemble.failure_reason("rw_x: refused: q2 is not finite\nstep 3 of 9\n") == "rw_x: refused: q2 is not finite"
    notes_only = "\n".join(log.splitlines()[:3])
    assert "prep cache" not in global_ensemble.failure_reason(notes_only)


def _parse(adder, *argv):
    parser = argparse.ArgumentParser()
    adder(parser.add_subparsers(dest="command"))
    return parser.parse_args(argv)


@pytest.mark.parametrize("flag", [["--members-per-card", "2"], ["--cards-per-member", "2"], ["--init-jobs", "2"],
                                  ["--prepare-ahead"]])
def test_a_word_that_changes_no_result_is_said_and_the_single_run_goes_on(tmp_path, capsys, flag):
    """Refusing it would stop a script that runs today. The line is on stderr: stdout holds the plan's JSON."""
    plans = []
    for more in ([], flag):
        args = _parse(global_door.add_global_parser, "global", "--row", "global-120km", "--cycle", "2026-10-16T00",
                      "--work-dir", str(tmp_path), "--stage", "plan", *more)
        assert global_door.run_global(args) == 0
        out, err = capsys.readouterr()
        plans.append(json.loads(out))
        plans[-1].pop("host_memory", None)      # what this computer has free at the moment, read anew by each plan
    assert plans[0] == plans[1]
    assert f"{flag[0]} acts only with --members" in err and ("--devices" in err) == (flag[0] == "--cards-per-member")


@pytest.mark.parametrize("flag", [["--ensemble-percentiles"], ["--stochastic-seed", "7"]])
@pytest.mark.parametrize("door", ["global", "global-cycle"])
def test_an_ensemble_word_without_members_is_refused_by_name(tmp_path, nothing_starts, flag, door):
    if door == "global":
        args = _parse(global_door.add_global_parser, "global", "--row", "global-120km", "--cycle", "2026-10-16T00",
                      "--work-dir", str(tmp_path), *flag)
        run, error = global_door.run_global, global_door.GlobalDoorError
    else:
        args = _parse(global_cycle.add_global_cycle_parser, "global-cycle", "--row", "global-120km", "--store",
                      str(tmp_path / "store"), *flag)
        run, error = global_cycle.run_global_cycle, global_cycle.CycleDriverError
    with pytest.raises(error, match=f"{flag[0]} .*give --members SPEC"):
        run(args)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("more", [["--skip", "products"], ["--stage", "forecast"]])
def test_percentiles_without_the_products_stage_are_refused(tmp_path, nothing_starts, more):
    args = _parse(global_door.add_global_parser, "global", "--row", "global-120km", "--cycle", "2026-10-16T00",
                  "--work-dir", str(tmp_path), "--source", "gefs", "--members", "1-5", "--ensemble-percentiles", *more)
    with pytest.raises(global_door.GlobalDoorError, match="--ensemble-percentiles .*products stage"):
        global_door.run_global(args)


def _cycle_argv(*flags):
    driver = object.__new__(global_cycle.Driver)
    driver.args = _parse(global_cycle.add_global_cycle_parser, "global-cycle", "--row", "global-120km", "--cycle",
                         "2026-10-16T00", "--store", "S", *flags)
    return driver.door_argv("2026-10-16T00", Path("RUN"))


def test_every_flag_of_the_cycle_door_is_handed_on_used_or_refused():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command")
    global_cycle.add_global_cycle_parser(commands)
    plain = _cycle_argv()
    # The driver's own, or read by it; the two switches travel inside --stochastic (cli._fold_stochastic_switches); the
    # writers' flags go through woof.output_formats.argument_values, which checks the files they name.
    elsewhere = {"help", "row", "cycle", "store", "forever", "keep", "rerun", "max_wait_minutes", "poll_seconds", "sppt",
                 "skeb", "output_format", "output_config", "icechunk_store", "numerics"}
    refused = {dest for _, dest, _, _ in global_cycle.NOT_PER_CYCLE}
    for action in commands.choices["global-cycle"]._actions:
        if action.dest in elsewhere | refused:
            continue
        flag = action.option_strings[0]
        other = next((str(c) for c in action.choices if c != action.default), None) if action.choices else "7"
        given = _cycle_argv(flag) if action.nargs == 0 else _cycle_argv(f"{flag}={other}")
        assert given != plain, f"global-cycle takes {flag} and drops it"


def test_a_cycle_line_with_none_of_them_starts_the_same_run_as_before():
    """The argument list e7b0550d2 made for the same two lines, word for word."""
    head = ["global", "--row", "global-120km", "--cycle", "2026-10-16T00", "--work-dir", "RUN", "--source"]
    assert _cycle_argv() == [*head, "gfs", "--members-per-card", "auto", "--init-jobs", "auto", "--export-field-set",
                             "surface"]
    assert _cycle_argv("--source", "gefs", "--members", "1-3", "--hours", "6", "--devices", "0", "--skip", "score",
                       "--forecast-arg=--physics-suite=tempo_edmf") == [
        *head, "gefs", "--hours", "6.0", "--devices", "0", "--members", "1-3", "--members-per-card", "auto",
        "--init-jobs", "auto", "--export-field-set", "surface", "--forecast-arg=--physics-suite=tempo_edmf",
        "--skip", "score"]


def test_a_vertical_grid_and_a_seed_reach_the_member_plan_of_a_cycle(tmp_path):
    lines = ["--source", "gefs", "--members", "1-3"]
    plans = []
    for more in ([], ["--vertical-spec", "l127-v3", "--stochastic-seed", "9"]):
        argv = _cycle_argv(*lines, *more)
        argv[argv.index("--work-dir") + 1] = str(tmp_path)
        plans.append(global_door.plan(_parse(global_door.add_global_parser, *argv)))
    before, after = plans
    assert {m["stochastic"]["seed"] for m in before["members"]} != {9}
    assert {m["stochastic"]["seed"] for m in after["members"]} == {9}
    assert (before["vertical"]["n_vert_levels"], after["vertical"]["n_vert_levels"]) == (55, 127)
    for old, new in zip(before["members"], after["members"]):
        grid = [argv[argv.index("--vertical-spec") + 1] for argv in (old["init_argv"], new["init_argv"])]
        assert grid[0] != grid[1], "the member's own start is built on the cycle's vertical grid"


def test_the_cycle_door_hands_on_values_the_global_door_reads_back():
    argv = _cycle_argv("--source", "gefs", "--members", "1-5", "--ensemble-percentiles", "--lagged", "0,6",
                       "--stochastic", '{"sppt": false}', "--accept-licence", "a", "--accept-licence", "b", "--waves", "on")
    back = _parse(global_door.add_global_parser, *argv)
    assert back.ensemble_percentiles is True and back.lagged == "0,6" and back.stochastic == '{"sppt": false}'
    assert back.accept_licence == ["a", "b"] and back.waves == "on" and back.members == "1-5"


@pytest.mark.parametrize("flag", [["--work-dir", "W"], ["--lead-hours", "6"], ["--from-last-hour"], ["--staged", "D"]])
def test_what_cannot_hold_for_every_cycle_is_refused_by_name(tmp_path, nothing_starts, flag):
    args = _parse(global_cycle.add_global_cycle_parser, "global-cycle", "--row", "global-120km", "--store",
                  str(tmp_path / "store"), *flag)
    with pytest.raises(global_cycle.CycleDriverError, match=f"does not take {flag[0]}: "):
        global_cycle.run_global_cycle(args)
    assert not (tmp_path / "store").exists()
