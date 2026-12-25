"""A misspelt option passed on to the forecast stops the command before anything is built or downloaded.

Until 0.7.15 the commands dropped a forwarded option the forecast does not have: ``--physics-suit=hrrrv5`` ran the
default suite, and ``--convektion=off`` built the mesh and fetched the start before the forecast said the word is unknown."""
from __future__ import annotations

import pytest

from woof.hex.cli import main

COMMANDS = {
    "regional": ["regional", "--point", "35.3,-97.5", "--fine-dx-m", "3000", "--radius-km", "100", "--source", "hrrr",
                 "--cycle", "2026-12-08T17", "--hours", "1", "--stage", "plan"],
    "global": ["global", "--row", "global-120km", "--cycle", "2026-12-08T12", "--hours", "1", "--stage", "plan"],
    "country": ["country", "--point", "1.35,103.8", "--radius-km", "150", "--source", "gfs", "--cycle", "2026-12-08T12", "--hours", "1", "--stage", "plan"],
    "mesh-plan": ["mesh-plan", "--global-mesh", "--point", "35.3,-97.5", "--fine-dx-m", "3000", "--radius-km", "100",
                  "--card", "rtx-5090"],
}


@pytest.mark.parametrize("command", COMMANDS)
@pytest.mark.parametrize("word,meant", [("--physics-suit=hrrrv5", "--physics-suite"), ("--convektion=off", "--convection"),
                                        ("--dynamics=config_smdvi=0.2", "config_smdiv")])
def test_a_misspelt_forwarded_option_stops_the_command(command, word, meant, tmp_path, capsys):
    argv = [*COMMANDS[command], f"--forecast-arg={word}"]
    if command != "mesh-plan":
        argv += ["--work-dir", str(tmp_path / "run")]
    try:
        code = main(argv)
    except SystemExit as stop:
        code = stop.code
    said = "".join(capsys.readouterr())
    assert code not in (0, None) and f"Did you mean {meant}?" in said, said[-900:]
    assert not (tmp_path / "run" / "mesh").exists()


@pytest.mark.parametrize("word", ["--physics-suit=hrrrv5", "--physics-suitee=hrrrv5"])
def test_the_forecast_command_takes_whole_option_names(word, capsys):
    with pytest.raises(SystemExit) as stop:
        main(["forecast", "--mesh", "x1.40962", "--init", "init.nc", "--out", "out", word])
    assert stop.value.code == 2 and "Did you mean --physics-suite?" in capsys.readouterr().err
