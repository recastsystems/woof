"""The manual's restart pages name what the program does (chapter 6.4, 6.5 and 6.7, and two entries of chapter 8).

THE BREAKAGE THIS PREVENTS (0.7.13 manual): it said a stopped run could only be run again from its start and told the
reader to pass --max-wind past a wind refusal that ended in 0.7.3, while the forecast kept rolling checkpoints, went on
from them by itself after an unstable step and had ``woof hex resume``. Each name the pages give is checked against the
code here, and the retired advice is checked gone.
"""
from pathlib import Path

from woof.hex import forecast_resume, rolling_checkpoint
from woof.hex.cli import build_parser

ROOT = Path(__file__).resolve().parents[1]
FORECAST = (ROOT / "docs" / "manual" / "06-forecast.md").read_text(encoding="utf-8")
TROUBLE = (ROOT / "docs" / "manual" / "08-troubleshooting.md").read_text(encoding="utf-8")


def _section(text, start, end):
    return text[text.index(start):text.index(end)]


def test_the_restart_section_names_what_the_forecast_does():
    restart = _section(FORECAST, "## 6.5 Restarting a run", "## 6.6 ")
    assert rolling_checkpoint.RECORD in restart and "WOOF_HEX_ROLLING_CHECKPOINTS=off" in restart
    assert f"{forecast_resume.RECOVERY}=off" in restart and forecast_resume.REQUEST in restart
    assert forecast_resume.MOST_HALVINGS == 2 and "second halving" in restart
    assert forecast_resume.PAST_THE_TROUBLE == 1800.0 and "half an hour of model time" in restart
    assert "woof hex resume FOLDER" in restart
    words = build_parser().parse_args(["resume", "run", "--hours", "48"])
    assert words.hours == 48.0
    # The worked example of a shorter step parses as the global door's own command.
    example = _section(restart, "```sh", "```\n\nGive")
    lines = [line.strip().rstrip("\\").strip() for line in example.splitlines()[1:]]
    second = " ".join(lines[2:4]).replace('"$PWD', "/tmp").replace('"', "").split()
    from woof.hex.option_spellings import own_words
    parser = build_parser()
    args = parser.parse_args(own_words(parser, second[2:]))
    assert args.command == "global" and args.row == "global-120km" and "--dt=360" in args.forecast_arg
    assert any(word.startswith("--restart-from") and word.endswith("checkpoint.2026-12-23_00.00.00.pkl")
               for word in args.forecast_arg) or "/tmp/run/forecast/checkpoint.2026-12-23_00.00.00.pkl" in args.forecast_arg
    # 60 h from the start on 360 s steps is a whole number of them, as the page says, and half the row's own step.
    assert 60 * 3600 % 360 == 0 and 60 * 3600 // 360 == 600
    from woof.hex import global_door
    table = global_door.load_table()
    row = next(row for row in table["rows"] if row["id"] == "global-120km")
    assert global_door.row_step(table["meshes"][row["mesh"]], {})["dt_seconds"] == 720.0


def test_the_old_words_are_gone():
    assert "re-run it from its init" not in FORECAST
    assert "Without a checkpoint a stopped forecast is run\nagain from its start" not in FORECAST
    unstable = _section(TROUBLE, "**`unstable mesh/timestep combination", "**`--out ... exists`**")
    assert "if the case's winds stay below\nthat, pass `--max-wind`" not in unstable
    assert "not a refusal" in unstable and "does not let an acoustically unstable step run" in unstable
    steps = _section(TROUBLE, "**`--hours H is not a whole number of steps", "**`--mesh 'NAME'")
    assert "(120, 100, 75, 60 and 20 s)" not in steps
