"""An ensemble that names no seed draws other random patterns on another day, at every door, and the same ones again for
the same start.  Fails with 0.7.15 as of 55d0b4bb3 (seed 53, or 1729 in s2s, at every order); passes with start-seed.patch.  No card."""
import json
from argparse import Namespace
from pathlib import Path

import pytest

from woof.hex import global_ensemble, moving_members, regional_ensemble, s2s_door, zoom_roster
from woof.hex.cli import build_parser
from woof.hex.stochastic import StochasticConfig

DAYS = ("2022-09-28T00", "2022-09-28T06", "2024-10-08T00")
TREE = Path(__file__).resolve().parents[1]


def streams(rows):
    return [StochasticConfig(**row["stochastic"]).member_seed for row in rows]


def moving(tmp_path, day, *words):
    case = json.loads((TREE / "verification/moving48/cases/tc-wp-2025110812.json").read_text())
    case.update(start_time=f"{day[:10]}_{day[11:]}:00:00", vertical_spec=str(TREE / "verification/vertical-specs/tc55-v1.json"))
    folder = tmp_path / day.replace(":", ""); folder.mkdir(exist_ok=True)
    (folder / "case.json").write_text(json.dumps(case))
    member = dict(name="start", dt_seconds=case["dt_seconds"])
    for key in ("grid", "static", "init", "mesh_rows"):
        (folder / key).write_text(key); member[key] = str(folder / key)
    (folder / "family.json").write_text(json.dumps([member]))
    (folder / "stage.json").write_text(json.dumps(dict(source="gfs", cycle=case["start_time"])))
    args = build_parser().parse_args(["moving-ensemble", "--case", str(folder / "case.json"), "--casedir", str(folder),
                                      "--out", str(folder / "out"), "--hours", "48", *words])
    return args, lambda: moving_members.moving_roster(args.case, args.casedir, count=args.count, seed=args.seed)


def globe(tmp_path, day, *words):
    args = build_parser().parse_args(["global", "--row", "global-120km", "--source", "gfs", "--cycle", day, "--members", "1-8",
                                      "--work-dir", str(tmp_path), *words])
    rows = global_ensemble.member_plan(dict(source="gfs", cycle=day, hours=24, paths=dict(work=str(tmp_path)), accepted_licences=(),
        commands=dict(init=["init-source", "--source", "gfs", "--cycle", day, "--out-dir", "X"])), list(range(1, 9)), None)
    for row in rows:
        global_ensemble._bind_stochastic(row, args, rows)
    return rows


def region(tmp_path, day, *words):
    args = regional_ensemble.regional_parser().parse_args(["--point=28.5,-80.6", "--radius-km", "220", "--fine-dx-m", "3000",
        "--background-km", "96", "--cycle", day, "--hours", "6", "--source", "hrrr", "--members", "1-8", "--work-dir", str(tmp_path), *words])
    start = f"{day[:10]}_{day[11:]}:00:00"
    rows = [dict(run_id=f"m{i}", member=i, provenance=dict(source="hrrr", source_cycle=start, source_member=None, lead_hours=0,
                                                           lag_hours=0, valid_time=start)) for i in range(1, 9)]
    regional_ensemble._member_stochastic(args, rows, rows)
    return rows


def long_range(tmp_path, day, *words):
    return s2s_door.plan(build_parser().parse_args(["s2s", "--row", "global-120km", "--source", "gfs", "--cycle", day, "--members", "8",
                                                    "--days", "30", "--work-dir", str(tmp_path / "w"), *words]))["members"]


DOORS = {"moving": (lambda *a: moving(*a)[1](), "--seed"), "global": (globe, "--stochastic-seed"),
         "regional": (region, "--stochastic-seed"), "s2s": (long_range, "--seed")}


@pytest.mark.parametrize("door", DOORS)
def test_another_day_draws_other_patterns_and_the_same_order_repeats(door, tmp_path):
    rows, _ = DOORS[door]
    found = [streams(rows(tmp_path, day)) for day in DAYS]
    assert len({s for day in found for s in day}) == 24, f"{door}: member k gets the same random pattern on every day"
    assert streams(rows(tmp_path, DAYS[0])) == found[0]


@pytest.mark.parametrize("door", DOORS)
def test_a_seed_that_is_asked_for_is_kept(door, tmp_path):
    rows, flag = DOORS[door]
    seeds = [[row["stochastic"]["seed"] for row in rows(tmp_path, day, flag, "53")] for day in DAYS[:2]]
    assert seeds[0] == seeds[1] == ([53 + i for i in range(1, 9)] if door == "s2s" else [53] * 8)


def test_a_region_plans_and_runs_with_one_seed(tmp_path):
    """The regional door binds its members twice: for its record, and again where the group of a card is started."""
    rows = region(tmp_path, DAYS[0])
    planned = [dict(row["stochastic"]) for row in rows]
    args = Namespace(stochastic=None, stochastic_seed=None)
    for row in rows:
        row["start_time"] = "2022-09-28_00:00:00"
    for row in rows:
        global_ensemble._bind_stochastic(row, args, rows)
    assert [row["stochastic"] for row in rows] == planned


def test_a_zoom_roster_row_without_a_seed():
    row = dict(id="m1", stochastic=dict(sppt=True, skeb=True))
    a, b = (zoom_roster.stochastic_options(row, 8, day)["seed"] for day in DAYS[:2])
    assert a != b and zoom_roster.stochastic_options(dict(row, stochastic=dict(sppt=True, seed=7)), 8, DAYS[0])["seed"] == 7


def test_resume_goes_on_with_the_seed_the_folder_was_begun_with(tmp_path, monkeypatch):
    """A checkpoint refuses another seed, so a folder begun by an older version (seed 53) must resume with 53."""
    args, _ = moving(tmp_path, DAYS[0], "--resume", "--devices", "0")
    out = Path(args.out); out.mkdir()
    (out / "ensemble-receipt.json").write_text(json.dumps(dict(members=[dict(id="member-001", stochastic=dict(seed=53, member=1))])))

    class Seen(Exception):
        pass

    def roster(*a, seed, **k):
        raise Seen(seed)
    monkeypatch.setattr(moving_members, "moving_roster", roster)
    with pytest.raises(Seen) as seen:
        moving_members.run_moving_ensemble(args)
    assert seen.value.args == (53,)


def test_the_number_is_fit_for_every_reader():
    from woof.hex.stochastic import start_seed
    assert start_seed("2022-09-28T00") == start_seed("2022-09-28_00:00:00") == start_seed("2022-09-28T00:00Z")
    hours = [f"{y}-{m:02d}-{d:02d}T{h:02d}" for y in (2024, 2025, 2026) for m in range(1, 13) for d in range(1, 29) for h in range(24)]
    seeds = {start_seed(h) for h in hours}
    assert len(seeds) > 0.999 * len(hours) and max(seeds) < 2**31 and all(type(s) is int for s in seeds)
    with pytest.raises(ValueError, match="year, month, day and hour"):
        start_seed("2022-09-28")
