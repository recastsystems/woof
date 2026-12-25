"""A plain member count on a 3 km domain over the lower 48 is built as the storm-scale set.

THE BREAKAGE THIS PREVENTS (20 Dec 2026 list): ``woof go CONFIG --members 10`` was the source's own runs up to 24 h
old, counted as much as the newest one, then copies of them with a wind offset of at most 0.5 m/s and small soil and
sea changes.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from types import SimpleNamespace
import tomllib

import pytest

from woof import fetch
from woof.ensemble import roster as R
from woof.ensemble import roster_door as D
from woof.ensemble import wofs_recipe as W

ALL_THERE = lambda source, cycle, leads: {"available": True}
PROBE = fetch.probe_cycle_window


@pytest.fixture(autouse=True)
def no_server(monkeypatch):
    monkeypatch.setattr("woof.fetch.probe_cycle_window", ALL_THERE)


def _config(folder, *extra, point="35.5,-97.5", cycle="2026-11-18T06", hours="12", dx="3", source="gfs-pressure"):
    from woof import domain_wizard
    parser = argparse.ArgumentParser()
    domain_wizard.register_cli(parser.add_subparsers(dest="command"))
    out = Path(folder) / "domain.toml"
    assert domain_wizard.domain_main(parser.parse_args(
        ["domain", f"--point={point}", "--root-dx", dx, "--grid", "200x180", "--hours", hours, "--cycle", cycle,
         "--source", source, "--out", str(out), *extra])) == 0
    return out


def _launch(config, **flags):
    args = SimpleNamespace(command="go", config=config, recipe=None, trajectories=None, roster=None, members=None,
                           dry_run=True, **{})
    vars(args).update(flags)
    W.prepare_launch(args)
    return args


def test_any_size_is_the_shipped_rows_in_order_then_more_of_the_same_kinds():
    shipped = {n: json.loads((D.PACKAGED_ROSTERS / f"roster-storm-scale-{n}.json").read_text(encoding="utf-8")) for n in (8, 16)}
    assert D.storm_scale_document(16)["rows"] == shipped[16]["rows"]
    assert [row["id"] for row in D.storm_scale_document(8)["rows"]] == [row["id"] for row in shipped[8]["rows"]]
    for count in (2, 5, 10, 36, 64, 100):
        roster = D.packaged_roster(f"storm-scale-{count}", datetime(2026, 11, 18, 6), hours=24)
        assert len(roster.rows) == count and roster.name == f"storm-scale-{count}"
    rows = D.storm_scale_document(100)["rows"]
    what = [json.dumps({k: v for k, v in row.items() if k not in ("id", "label")}, sort_keys=True) for row in rows]
    assert len(set(what)) == len(rows), "no member is another under a new name"
    for row in rows:
        D._physics(SimpleNamespace(document={"regional": {"physics": "hrrr"}}), row, {})
    with pytest.raises(D.RosterRefusal):
        D.storm_scale_document(0)


def test_a_case_from_before_rrfs_takes_the_next_rows():
    rows = D.storm_scale_document(8, posted=lambda source, back: source != "rrfs")["rows"]
    assert [row["id"] for row in rows] == ["m1", "m3", "m4", "m6", "m7", "m8", "m10", "m11"]
    assert ("rrfs", 0) in D._row_needs(D.storm_scale_document(2)["rows"][1])
    # A server that was not heard, or a run of the last hours, is not a missing run; an archive's dates are read first.
    now = datetime(2026, 11, 20)
    unheard = lambda source, cycle, leads: {"available": None}
    absent = lambda source, cycle, leads: {"available": False}
    assert D._posted("rrfs", datetime(2026, 11, 18), now=now, probe=unheard)
    assert not D._posted("rrfs", datetime(2026, 11, 18), now=now, probe=absent)
    assert D._posted("rrfs", datetime(2026, 11, 19, 18), now=now, probe=absent)
    assert not D._posted("ifs", datetime(2020, 5, 1), now=now, probe=ALL_THERE)
    assert not D._posted("gefs", datetime(2019, 5, 1), now=now, probe=ALL_THERE)


def test_a_plain_count_is_the_storm_scale_set(tmp_path, capsys):
    config = _config(tmp_path)
    args = _launch(config, members=10)
    assert args.members is None and args.recipe is None and str(args.roster) == "storm-scale-10"
    said = capsys.readouterr().out
    assert "10 members built as the storm-scale set" in said and "RRFS start" in said and "--recipe wofs" in said
    roster = D._roster_argument(args, log=lambda *_: None)
    assert len(roster.rows) == 10 and roster.hours == 12 and roster.document["cycle"].startswith("2026-11-18T06")
    starts = {json.dumps(row["start"]) for row in roster.rows}
    assert len(starts) >= 3, "HRRR, RRFS and an earlier HRRR start"
    assert "ensemble" not in tomllib.loads(Path(args.config).read_text(encoding="utf-8"))


def test_without_a_network_the_runs_are_asked_for_once(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS (24 Dec 2026): each run was asked for three times with pauses, 80 s before the first line,
    and ``--readiness --no-probe`` ("ask no host") asked all the same."""
    config = _config(tmp_path)
    monkeypatch.setattr("woof.fetch.probe_cycle_window", PROBE)      # the real one, on a machine without a network
    asked, pauses = [], []

    def unheard(url, **_):
        asked.append(url)
    monkeypatch.setattr("woof.fetch_endpoints.object_answer", unheard)
    monkeypatch.setattr("time.sleep", pauses.append)
    assert str(_launch(config, members=10).roster) == "storm-scale-10"
    first = [url for url in asked if url == asked[0]]
    assert len(first) == 3 and len(set(asked)) > 3 and pauses, "the first run is asked for again, after a pause"
    assert len(pauses) < len(set(asked)), "and the later ones once"
    asked.clear()
    assert str(_launch(config, members=10, readiness=True, no_probe=True).roster) == "storm-scale-10" and not asked


@pytest.mark.parametrize("why, make, flags", [
    ("Europe", {"point": "48.0,11.0"}, {}),
    ("a coarse grid", {"dx": "9"}, {}),
    ("a start between the global runs", {"cycle": "2026-11-18T06"}, {"_start": 9}),
    ("a ladder control", {}, {"wind_amplitude": 0.0}),
    ("its own seed", {}, {"ensemble_seed": 7}),
    ("one member", {}, {"members": 1}),
])
def test_elsewhere_the_ladder_keeps_its_own_members(tmp_path, monkeypatch, why, make, flags):
    config = _config(tmp_path, **make)
    if flags.pop("_start", None):
        monkeypatch.setattr(D, "_config_clock", lambda _config: (datetime(2026, 11, 18, 9), 12))
    args = _launch(config, **{"members": 6, **flags})
    assert args.roster is None
    table = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))["ensemble"]
    assert table["recipe"] == "wofs" and table["members"] == flags.get("members", 6)
    # The ladder's own members: none more than 12 h old, and stochastic physics wherever a run is used twice.
    assert max(row["lag_hours"] for row in table["provenance"]) <= 12
    filled = any(row["rung"] == W.RUNG_FILL for row in table["provenance"])
    assert ("stochastic" in table) is filled
    if filled:
        assert table["stochastic"] == {"sppt": True, "skebs": True}


def test_a_named_recipe_or_roster_is_left_alone(tmp_path):
    config = _config(tmp_path)
    args = _launch(config, members=6, recipe="wofs")
    assert args.roster is None and ".wofs-" in str(args.config)
    args = _launch(config, roster=Path("storm-scale-8"))
    assert str(args.roster) == "storm-scale-8" and getattr(args, "_roster_document", None) is None


def test_each_runs_own_command_drops_the_count_and_keeps_the_rest(tmp_path, monkeypatch):
    config = _config(tmp_path)
    monkeypatch.setattr("sys.argv", ["woof", "ensemble", str(config), "--members", "10", "--products", "refl",
                                     "--cycle=2026-11-18T06", "--dry-run"])
    args = _launch(config, members=10)
    args.roster = "stamped.json"
    line = D._child_argv(args, tmp_path / "child.toml", [{"id": "m1"}, {"id": "m2"}], donor=None, per_card=2, outdir=None)
    assert "--members" not in line and str(config) not in line and not any(word.startswith("--cycle") for word in line)
    assert line[line.index("--products") + 1] == "refl" and "--dry-run" in line
    assert line[line.index("--roster-rows") + 1] == "m1,m2"


def test_a_source_with_enough_members_has_no_stochastic_physics():
    start = datetime(2026, 11, 18, tzinfo=timezone.utc)
    end = start + timedelta(hours=12)
    ladder = W.plan_ladder(source="gefs", cycle=start, start=start, end=end, options=W.WofsOptions(members=20))
    assert "stochastic" not in ladder.ensemble_table()
    kept = W.plan_ladder(source="gfs", cycle=start, start=start, end=end, options=W.WofsOptions(members=10))
    assert kept.ensemble_table({"stochastic": {"skebs": False}})["stochastic"] == {"sppt": True, "skebs": False}


def _noise_of_every_member(tmp_path, monkeypatch, count, cards, per_card):
    """``{row id: seed}`` as each of the command's own runs resolves it, and the rows that are one run twice."""
    from woof.ensemble.recipe_door import plan_recipe
    from woof.ensemble.request import EnsembleRequest
    from woof.experiment import load_experiment
    config = _config(tmp_path, "--card", "24gb")
    args = _launch(config, members=count, cards="all", members_per_card=per_card, outdir=None, roster_rows=None,
                   roster_donor=None, cycle=None)
    roster = D._roster_argument(args, log=lambda *_: None)
    monkeypatch.setattr("sys.argv", ["woof", "go", str(config), "--members", str(count), "--dry-run"])
    seeds = {}

    def launch(argv, env, log):
        child = next(Path(word) for word in argv if str(word).endswith(".toml"))
        target, plan = D.plan(roster, child, rows=argv[argv.index("--roster-rows") + 1], dry_run=True,
                              log=lambda *_: None, visible=("0",))
        raw = tomllib.loads(Path(target).read_text(encoding="utf-8"))
        request = EnsembleRequest.from_mapping(raw["ensemble"])
        recipe = plan_recipe(EnsembleRequest.from_mapping(request.receipt()), raw, load_experiment(target))
        for member, row in zip(recipe.members, plan["members"]):
            assert member.seed == request.provenance[member.index]["seed"]
            if row["stochastic"]:
                seeds[row["row"]] = member.seed
        return SimpleNamespace(poll=lambda: 0)

    D.run_groups(args, roster, D.row_groups(roster, D.selected_rows(roster, None)), log=lambda *_: None,
                 launch=launch, visible=tuple(str(card) for card in range(cards)), poll_seconds=0)
    return seeds


def test_every_member_under_stochastic_physics_has_its_own_noise_however_the_cards_are_shared(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS (21 Dec 2026): each card's pair is its own run and counted its members from 0, so the
    ten members of sixteen under stochastic physics drew two noise fields (one with a member a card), while their
    records named the table's seeds 3 to 16; of 64 members 22 were another member run again."""
    found = []
    for name, cards, per_card in (("two", 8, "2"), ("one", 16, "1"), ("none", 1, "4")):
        folder = tmp_path / name
        folder.mkdir()
        seeds = _noise_of_every_member(folder, monkeypatch, 16, cards, per_card)
        assert len(seeds) == 10 and len(set(seeds.values())) == 10, seeds
        found.append(seeds)
    assert found[0] == found[1] == found[2], "a member's noise is its row's, not its place on a card"


def test_a_variants_seed_needs_stochastic_physics_and_leaves_other_ensembles_alone():
    from woof.ensemble.member_variants import normalize_member_variants
    from woof.ensemble.request import EnsembleRequest
    from woof.ensemble.seeds import member_seed, variant_seed
    rows = [{"name": "a", "seed": 14}, {"name": "b", "seed": 3}]
    assert [variant_seed(7, i, normalize_member_variants(rows, 2)) for i in (0, 1)] == [member_seed(7, 14), member_seed(7, 3)]
    assert [variant_seed(7, i, v) for v in ((), [{"name": "a"}, {"name": "b"}]) for i in (0, 1)] == [
        member_seed(7, 0), member_seed(7, 1)] * 2
    with pytest.raises(ValueError, match="belongs to stochastic physics"):
        EnsembleRequest(2, recipe="member-roster", member_variants=rows)
    with pytest.raises(ValueError, match="identical"):
        normalize_member_variants([{"name": "a", "seed": 3}, {"name": "b", "seed": 3}], 2)
    with pytest.raises(ValueError, match="whole number"):
        normalize_member_variants([{"name": "a", "seed": 1.5}], 1)
