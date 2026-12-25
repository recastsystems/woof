"""``woof domain --two-way``: a storm the nest builds reaches the outer map.

The command always wrote ``feedback = 0`` and had no option for anything else.
"""
import re

import pytest

from woof.cli import main as cli_main
from woof.experiment import load_experiment


@pytest.mark.parametrize("flag, feedback", [((), 0), (("--two-way",), 1)])
def test_the_flag_writes_the_switch(tmp_path, flag, feedback):
    out = tmp_path / "run.toml"
    assert cli_main(["domain", "--point", "39.7,-96.6", "--vram-gib", "24",
                     "--ladder", "12-3", "--cycle", "2026-05-26T12", "--hours", "6",
                     "--source", "gfs", "--out", str(out), *flag]) == 0
    text = out.read_text(encoding="utf-8")
    assert re.search(rf"(?m)^feedback = {feedback}$", text)
    assert load_experiment(out).feedback == feedback


def test_a_single_grid_has_nothing_to_write_back(tmp_path, capsys):
    out = tmp_path / "run.toml"
    assert cli_main(["domain", "--point", "39.7,-96.6", "--vram-gib", "24",
                     "--ladder", "12", "--cycle", "2026-05-26T12", "--hours", "6",
                     "--source", "gfs", "--out", str(out), "--two-way"]) == 2
    said = capsys.readouterr().err
    assert "--two-way" in said and "--ladder" in said
    assert not out.exists()
