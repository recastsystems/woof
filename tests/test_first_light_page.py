"""The first tutorial does what it says it does.

FIRST-LIGHT.md promised a 12, 3, 1 and 0.5 km nest and printed its table, but
the command above the table had lost its ladder: pasted, it wrote one 12 km
domain 6000 km wide and a 90 x 50 degree download.  The commands of the page
are run here, and the table is the one they print.
"""
from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

PAGE = Path(__file__).parents[1] / "docs" / "public" / "FIRST-LIGHT.md"
TEXT = PAGE.read_text(encoding="utf-8")


def _commands() -> list[list[str]]:
    """Every complete ``woof domain`` line of the page that names a dated cycle."""
    found = []
    for block in re.findall(r"^```bash\n(.*?)^```", TEXT, re.M | re.S):
        for line in block.replace("\\\n", " ").splitlines():
            words = shlex.split(line, comments=True)
            if words[:2] == ["woof", "domain"] and "latest" not in words:
                found.append(words[1:])
    return found


def _run(words, tmp_path, name="page.toml"):
    from woof.cli import main

    words = list(words)
    out = tmp_path / name
    words[words.index("--out") + 1] = str(out)
    assert main(words) == 0
    return tomllib.loads(out.read_text(encoding="utf-8"))


def test_the_page_still_has_its_commands():
    assert len(_commands()) == 3


@pytest.mark.parametrize("words", _commands(), ids=lambda w: " ".join(w[4:9]))
def test_each_command_writes_the_ladder_the_page_names(words, tmp_path, capsys):
    domains = _run(words, tmp_path)["domain"]
    if "--ladder" in words:
        steps = [float(v) for v in words[words.index("--ladder") + 1].split("-")]
        assert len(domains) == len(steps) == 4
        assert domains[0]["dx"] == 1000.0 * steps[0]
    else:
        chain = words[words.index("--chain") + 1].split(",")
        assert [d["parent_grid_ratio"] for d in domains[1:]] == [int(v) for v in chain]


@pytest.mark.skipif(sys.platform == "win32", reason="the page prints the Linux table")
def test_the_printed_table_is_this_releases(tmp_path, capsys):
    first = list(_commands()[0])
    assert "--explain" in first
    first[first.index("--out") + 1] = str(tmp_path / "page.toml")
    # A process of its own, with no switch set, as a reader runs it: a test session turns the fast parts off, and they
    # change the price.
    env = {key: value for key, value in os.environ.items() if not key.startswith(("GPUWM_", "WOOF_", "ARWEN_"))}
    env.update(GPUWM_NO_LOCAL_GPU="1", PYTHONPATH=str(PAGE.parents[2]))
    printed = subprocess.run([sys.executable, "-m", "woof", *first], env=env, cwd=tmp_path, capture_output=True,
                             text=True, timeout=600).stdout
    rows = [line for line in TEXT.splitlines() if re.match(r"  d0\d ", line)]
    assert len(rows) == 4
    def read(lines):
        found = [re.match(r"  d0\d +([\d.]+) km +(\d+) x (\d+) +(\S+) s ", line)
                 for line in lines]
        return [(float(m[1]), int(m[2]), int(m[3]), m[4]) for m in found if m]

    mine, page = read(printed.splitlines())[:4], read(rows)
    assert [(dx, dt) for dx, _, _, dt in mine] == [(dx, dt) for dx, _, _, dt in page]
    for (_, nx, ny, _), (_, page_nx, page_ny, _) in zip(mine, page):
        assert abs(nx - page_nx) <= 0.05 * page_nx and abs(ny - page_ny) <= 0.05 * page_ny
