"""The forecast's own flags work directly on every command that runs a forecast (woof.hex.forecast_flags).

THE BREAKAGE THIS PREVENTS (woof hex 0.7.13): ``woof hex regional ... --physics-suite hrrrv5`` and ``woof hex global
... --dt 300`` stopped at "unrecognized arguments"; the suite and the step were reachable only as a flag inside a flag.
"""
from __future__ import annotations

import pytest

from woof.hex.cli import build_parser, join_negative_coordinates
from woof.hex.option_spellings import leaf, own_words

COMMANDS = {
    "regional": ["regional", "--point", "39,-98", "--cycle", "2026-12-07T00", "--work-dir", "w"],
    "global": ["global", "--row", "global-120km", "--cycle", "2026-12-07T00", "--work-dir", "w"],
    "run-plan": ["run-plan", "--row", "global-120km", "--cycle", "2026-12-07T00", "--work-dir", "w"],
    "country": ["country", "--region", "france", "--cycle", "2026-12-07T00", "--work-dir", "w"],
    "mesh-plan": ["mesh-plan", "--global-mesh", "--point", "39,-98", "--fine-km", "3"],
    "ensemble": ["ensemble", "--manifest", "m.json", "--out", "o"],
    "moving fixed": ["moving", "fixed", "--out", "o", "--hours", "6"],
    "moving run": ["moving", "run", "--out", "o"],
}
SAME = [
    (["--physics-suite", "hrrrv5"], ["--physics-suite=hrrrv5"]),
    (["--physics-suite=hrrrv5"], ["--physics-suite=hrrrv5"]),
    (["--dt", "15"], ["--dt=15"]),
    (["--physics", "config_microp_scheme=mp_nssl2m", "--convection", "off"],
     ["--physics=config_microp_scheme=mp_nssl2m", "--convection=off"]),
    (["--checkpoint-hours", "6,12", "--restart-from=w/c.pkl"], ["--checkpoint-hours=6,12", "--restart-from=w/c.pkl"]),
    (["--no-monotonic", "--ngw"], ["--no-monotonic", "--ngw"]),
]


@pytest.mark.parametrize("command", COMMANDS)
@pytest.mark.parametrize("typed, handed", SAME, ids=lambda words: " ".join(words))
def test_a_forecast_flag_is_taken_as_written(command, typed, handed):
    argv = COMMANDS[command]
    parser = build_parser(argv[0])
    owned = leaf(parser, argv)._option_string_actions
    if typed[0].partition("=")[0] in owned:
        pytest.skip(f"{command} has its own {typed[0]}")
    out = own_words(parser, [*argv, *typed])
    kept = [word.split("=", 1)[1] for word in out if word.startswith("--forecast-arg=")]
    assert kept == handed


@pytest.mark.parametrize("command", ["regional", "global", "run-plan", "country", "ensemble"])
def test_the_command_hands_the_same_list_as_the_older_spelling(command):
    argv = COMMANDS[command]

    def parsed(*words):
        parser = build_parser(argv[0])
        return parser.parse_args(own_words(parser, join_negative_coordinates([*argv, *words]))).forecast_arg

    assert parsed("--physics-suite", "hrrrv5", "--dt", "20") == parsed(
        "--forecast-arg=--physics-suite=hrrrv5", "--forecast-arg=--dt=20") == ["--physics-suite=hrrrv5", "--dt=20"]


@pytest.mark.parametrize("words, said", [
    (["--physics-suite"], "--physics-suite: expected one argument"),
    (["--radiation-seconds", "often"], "--radiation-seconds: invalid float value"),
    (["--physics-mode", "best"], "--physics-mode: invalid choice"),
])
def test_a_flag_the_forecast_would_not_read_is_refused_as_the_command_starts(words, said, capsys):
    argv = [*COMMANDS["regional"], *words]
    with pytest.raises(SystemExit):
        own_words(build_parser("regional"), argv)
    assert said in capsys.readouterr().err


@pytest.mark.parametrize("word", ["--init", "--lbc-dir", "--scratch", "--receipt"])
def test_what_the_command_sets_itself_is_not_taken_from_the_line(word):
    argv = [*COMMANDS["regional"], word, "x"]
    assert own_words(build_parser("regional"), argv) == argv


def test_the_help_says_so():
    text = " ".join(build_parser("regional")._subparsers._group_actions[0].choices["regional"].format_help().split())
    assert "Every flag of `woof hex forecast`" in text and "--physics-suite NAME" in text


def test_the_ensemble_adds_the_lines_flags_to_every_member(tmp_path):
    import json

    from woof.hex import ensemble

    files = {}
    for key in ("grid", "static", "mesh_rows", "native_template"):
        files[key] = key + ".x"
        (tmp_path / files[key]).write_text("x")
    members = []
    for number in (1, 2):
        (tmp_path / f"i{number}.nc").write_text("x")
        members.append({"id": f"m{number}", "init": f"i{number}.nc", "source": "GEFS"})
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"schema": ensemble.SCHEMA, "resolution_km": 60, "start_time": "2026-12-07_00:00:00",
                                    "mesh": "x1.40962", "members": members, "forecast_flags": ["--convection=off"],
                                    **files}))
    data = ensemble.read_manifest(manifest, 2, 60, forecast_flags=["--dt=300"])
    assert data["forecast_flags"] == ["--convection=off", "--dt=300"]
