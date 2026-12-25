"""``woof go`` with a source and a centre point runs one forecast.

2026-12-20: ``woof go --source hrrr --init 2026-12-20T12 --center 39.0,-96.0``
planned "wofs ladder: 36 members (1 source, 17 time-lagged, 18 fill)".
"""
from datetime import datetime
from pathlib import Path
import tomllib

import pytest

from woof import fetch
from woof.cli import build_parser
from woof.ensemble import wofs_recipe


@pytest.fixture(autouse=True)
def here(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(fetch, "resolve_latest_cycle",
                        lambda source, last_hour, **_kw: datetime(2026, 12, 20, 12))


def _launch(*flags, command="go"):
    args = build_parser().parse_args([command, *flags, "--card", "24gb"])
    wofs_recipe.prepare_launch(args)
    return args, tomllib.loads(Path(args.config).read_text(encoding="utf-8"))


@pytest.mark.parametrize("source, km", [("hrrr", 3.0), ("gfs", 3.0)])
def test_a_source_and_a_centre_point_make_one_forecast(capsys, source, km):
    args, config = _launch("--source", source, "--init", "2026-12-20T12", "--center", "39.0,-96.0")
    said = capsys.readouterr().out
    assert "ensemble" not in config and args.members is None
    assert "ladder:" not in said and "members" not in said and "next:" not in said
    assert config["fetch"]["source"] == source and config["fetch"]["cycle"] == "2026-12-20T12"
    assert len(config["domain"]) == 1 and config["domain"][0]["dx"] == km * 1000.0
    assert Path(args.config).is_relative_to(Path("forecasts").resolve())


def test_a_centre_point_alone_takes_the_newest_cycle_that_covers_it(capsys):
    for point, source in (("39.0,-96.0", "hrrr"), ("48.9,2.3", "gfs")):
        args, config = _launch("--center", point)
        assert config["fetch"]["source"] == source and config["fetch"]["cycle"] == "2026-12-20T12"
        assert args.members is None and "ensemble" not in config


def test_cycle_is_read_once_and_the_length_member_and_history_reach_the_config():
    args, config = _launch("--source", "hrrr", "--cycle", "2026-12-20T06", "--center", "39.0,-96.0",
                           "--hours", "12", "--history-interval", "1800")
    assert config["fetch"]["cycle"] == "2026-12-20T06" and args.cycle is None
    assert config["experiment"]["run_seconds"] == 12 * 3600.0
    assert config["domain"][0]["history_interval_s"] == 1800.0
    _, config = _launch("--source", "hrrr", "--init", "2026-12-20T12", "--center", "39.0,-96.0",
                        "--spacing-km", "4", "--levels", "40")
    assert config["domain"][0]["dx"] == 4000.0 and config["shared"]["nz"] == 40
    _, config = _launch("--source", "gefs", "--member", "p05", "--init", "2026-12-20T12", "--center", "39.0,-96.0")
    assert config["fetch"]["member"] == "p05" and "ensemble" not in config


@pytest.mark.parametrize("command, flags, count", [
    ("ensemble", ("--source", "hrrr"), wofs_recipe.DEFAULT_MEMBERS),
    ("go", ("--source", "hrrr", "--members", "6"), 6),
    ("go", ("--source", "hrrr:4"), 4),
    ("go", ("--source", "hrrr:2,gfs:2"), 4),
    ("go", ("--source", "hrrr", "--recipe", "wofs"), wofs_recipe.DEFAULT_MEMBERS),
    ("go", ("--source", "hrrr", "--max-lag-hours", "0"), wofs_recipe.DEFAULT_MEMBERS)])
def test_an_ensemble_is_still_made_where_one_is_asked_for(capsys, command, flags, count):
    args, config = _launch(*flags, "--init", "2026-12-20T12", "--center", "39.0,-96.0", command=command)
    said = capsys.readouterr().out
    if args.members is None:  # a plain count on a 3 km HRRR grid runs as the storm-scale set of that size
        assert len(args._roster_document["rows"]) == count
        assert f"ensemble: {count} members built as the storm-scale set" in said
    else:
        assert args.members == count and f"wofs ladder: {count} members" in said


def test_a_launch_with_no_place_says_what_to_give():
    with pytest.raises(wofs_recipe.LadderRefusal, match="--center LAT,LON to make and run one forecast"):
        _launch("--source", "hrrr")
