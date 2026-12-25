# SPDX-License-Identifier: Apache-2.0
"""Options and names that scripts written for WOOF 1.2.11 use still answer."""
from __future__ import annotations

import subprocess
import sys

import pytest


def _woof(*words):
    return subprocess.run([sys.executable, "-m", "woof.cli", *words], capture_output=True, text=True, timeout=300)


def test_run_takes_the_vapor_relaxation_choice_for_wrf_inputs_and_names_the_key_for_a_configuration():
    text = _woof("run", "--help").stdout
    assert "--qv-relaxation-mass" in text
    said = _woof("run", "some.toml", "--qv-relaxation-mass", "step_start")
    assert said.returncode == 2 and "Set qv_relaxation_mass in CONFIG" in said.stderr


def test_the_choice_reaches_the_door_as_its_scheme_selector():
    from woof.wrfinput_door import check_scheme_selectors
    check_scheme_selectors({"qv_relaxation_mass": "step_start"})


@pytest.mark.parametrize("word, code", [("allow", 0), ("refuse", 0), ("other", 2)])
def test_sensitivity_takes_held_radiation(word, code):
    import argparse
    from woof.ad import cli
    parser = argparse.ArgumentParser()
    cli.register_cli(parser.add_subparsers())
    words = ["sensitivity", "case", "--steps", "2", "--measure", "th", "--held-radiation", word]
    if code:
        with pytest.raises(SystemExit):
            parser.parse_args(words)
    else:
        assert parser.parse_args(words).held_radiation == word


def test_the_river_demo_runs_as_a_module():
    done = subprocess.run([sys.executable, "-m", "woof.hydro_demo", "--help"], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and "--dry-run" in done.stdout and "--prepare-only" in done.stdout


@pytest.mark.parametrize("name", ["HILLCLIMB_RDA_PYTHON", "HILLCLIMB_RDA_PYTHONPATH", "HILLCLIMB_TRAIN_POOL", "WOOF_RDA",
                                  "WOOF_RDA_PYTHON"])
def test_a_hillclimb_setting_answers_under_both_spellings(name):
    from woof import _env
    for spelling in ("WOOF_HEX_", "GPUWM_HEX_"):
        environ = {spelling + name: "here"}
        _env.apply(environ)
        assert environ["GPUWM_HEX_" + name] == "here"
