"""The uv lines a reader copies from the pages start.

THE BREAKAGE THIS PREVENTS: the README of 3.1.0 gave the install for several
cards as ``uv pip install ... --prefer-binary``.  uv has no such option (0.12.13
and 0.13.17: "unexpected argument"), so the line stopped before it installed
anything.  Its extra, ``all-cu13``, also brings ``wrf-rust``, which publishes no
wheel for free-threaded Python and then wants a Rust compiler.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
PIP_ONLY = ("--prefer-binary", "--user", "--ignore-installed", "--force-reinstall ")


def uv_lines():
    for page in PAGES:
        for number, line in enumerate(page.read_text(encoding="utf-8").splitlines(), 1):
            for part in line.split("&&"):
                if re.match(r"\s*uv pip install\b", part):
                    yield f"{page.relative_to(ROOT).as_posix()}:{number}", part.strip(), line


def test_no_uv_line_names_an_option_of_pip():
    wrong = [f"{at}: {part}" for at, part, _ in uv_lines() if any(option in part + " " for option in PIP_ONLY)]
    assert not wrong, wrong


def test_free_threaded_lines_ask_for_no_extra_that_needs_a_compiler():
    lines = [(at, part) for at, part, line in uv_lines() if "--python 3.14t" in line]
    if not lines:                                 # (WOOF) docs/install.md gives the line, the README does not
        pytest.fail("no page names the free-threaded install any more")
    wrong = [f"{at}: {part}" for at, part in lines if re.search(r"\[[^\]]*\b(all|render)\b", part)]
    assert not wrong, wrong
