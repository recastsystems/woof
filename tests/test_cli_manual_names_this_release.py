"""The command-line manual names the release it ships with, and every command its reference lists exists.

The breakage it prevents (item 182 of 20 Dec 2026): the 3.0.20 README linked a manual titled "ArWen 2.7
command-line user manual" that said "This manual describes the 2.7 interface", two generations old.
The version the manual names is now the package's; a release that bumps one without the other fails here.
"""
from __future__ import annotations

import re
import tomllib
from pathlib import Path
import pytest

pytestmark = pytest.mark.skip(reason="(WOOF) the manual is gpuwm's page; WOOF's own is docs/cli.md")

REPO = Path(__file__).resolve().parents[1]
MANUAL = REPO / "docs" / "public" / "CLI-USER-MANUAL.md"


def test_the_manual_names_the_package_version_and_no_other():
    version = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    text = MANUAL.read_text(encoding="utf-8")
    head = "\n".join(text.splitlines()[:6])
    assert f"woof {version}" in head, f"the manual's opening does not name woof {version}"
    assert not re.search(r"\bArWen \d+\.\d+\b", text.splitlines()[0]), text.splitlines()[0]
    assert "describes the 2.7 interface" not in text


def test_every_command_in_the_reference_table_is_a_gpuwm_command():
    from woof.cli import build_parser

    parser = build_parser()
    commands = set()
    for action in parser._actions:
        if hasattr(action, "choices") and isinstance(action.choices, dict):
            commands |= set(action.choices)
    text = MANUAL.read_text(encoding="utf-8")
    section = text[text.index("## 16. Command reference"):text.index("## 17.")]
    listed = set()
    for cell in re.findall(r"^\| `([^`]+)`(?: / `([^`]+)`)? \|", section, re.M):
        listed |= {name for name in cell if name}
    assert len(listed) > 15, listed
    assert listed <= commands, sorted(listed - commands)
