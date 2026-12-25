"""Every ``woof`` command the ensemble and sounding pages show is one the program takes.

THE BREAKAGE THIS PREVENTS (20 Dec 2026 list): the storm-scale example's first line left out the required ``--out`` and
stopped before anything ran.  The commands are read out of the pages and parsed by the program's own parser."""
from pathlib import Path
import re
import shlex

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = ("docs/public/ENSEMBLE.md", "docs/soundings.md", "docs/ncep-suite.md")


def documented_commands(page):
    text = (ROOT / page).read_text(encoding="utf-8")
    for block in re.findall(r"^```(?:sh|bash|console|shell)?\n(.*?)^```", text, flags=re.S | re.M):
        for line in block.replace("\\\n", " ").splitlines():
            line = line.strip().removeprefix("$ ")
            if line.startswith("woof "):
                yield shlex.split(line, comments=True)[1:]


@pytest.mark.parametrize("page", PAGES)
def test_every_documented_command_parses(page, capsys):
    from woof.cli import build_parser
    commands = list(documented_commands(page))
    assert commands, f"{page} shows no woof command"
    for argv in commands:
        try:
            build_parser().parse_args(argv)
        except SystemExit:
            pytest.fail(f"{page}: woof {' '.join(argv)}: {capsys.readouterr().err.splitlines()[-1]}")
