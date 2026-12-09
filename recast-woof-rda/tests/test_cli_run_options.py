"""`run` forwards the fast cycle driver's options, refuses an RRFS start for the fast engine, and keeps the
fast-only options away from the 4dvar engine."""
from __future__ import annotations

from unittest import mock

from woof_rda import cli
from woof_rda.engines.fast import cycle_driver


def test_fast_forwards_the_drivers_options():
    seen = []
    with mock.patch.object(cycle_driver, "main", side_effect=lambda argv: seen.append(list(argv)) or 0):
        rc = cli.main(["run", "--engine", "fast", "--gpus", "0", "--out-dir", "o", "--cold-window-min", "30",
                       "--public-label", "Rapid-Update Forecast", "--checkpoint-mode", "cold", "--no-control-maps"])
    assert rc == 0
    argv = seen[0]
    assert argv[argv.index("--cold-window-min") + 1] == "30"
    assert argv[argv.index("--public-label") + 1] == "Rapid-Update Forecast"
    assert argv[argv.index("--checkpoint-mode") + 1] == "cold"
    assert "--no-control-maps" in argv


def test_fast_refuses_an_rrfs_start(capsys):
    with mock.patch.object(cycle_driver, "main", side_effect=AssertionError("must not run")):
        rc = cli.main(["run", "--engine", "fast", "--background", "rrfs", "--out-dir", "o"])
    assert rc == 3
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and err[0].startswith("REFUSED (rc=3)") and "HRRR only" in err[0]


def test_fourdvar_refuses_fast_only_options(capsys):
    for flag in (["--cold-window-min", "30"], ["--public-label", "x"], ["--checkpoint-mode", "warm"],
                 ["--no-control-maps"]):
        rc = cli.main(["run", "--engine", "4dvar", "--start", "2025-03-15T18:00:00Z", "--out-dir", "o", *flag])
        assert rc == 3
        assert flag[0] in capsys.readouterr().err
