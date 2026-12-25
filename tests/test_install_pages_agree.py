"""Item 179: the install pages say what the release installs and builds.

The install page said RW-WPS had no package while `pip install recast-woof`
brings it, counted nine cargo workspaces above a table of 27, the setup
page linked a README section that no longer existed, and the AMD page
installed woof hex 0.7.5 beside gpuwm 3.0.20.
"""
from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _read(path):
    return (REPO / path).read_text(encoding="utf-8")


def _anchor(heading: str) -> str:
    text = re.sub(r"[`*_\[\]()]", "", heading.strip().lower())
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def test_the_workspace_table_is_what_install_sh_builds():
    script = _read("install.sh")
    built = set(re.findall(r"\( cd tools/([\w-]+) && cargo build", script))
    loop = re.search(r"for workspace in ([^;]+); do", script)
    built |= set(loop.group(1).split())
    page = _read("docs/install.md")
    table = set(re.findall(r"^\| `tools/([\w-]+)` \|", page, re.M))
    assert table == built
    words = re.search(r"They build the (\d+) cargo workspaces", page)
    assert words and int(words.group(1)) == len(built)


def test_every_link_into_the_readme_lands_on_a_heading():
    headings = {_anchor(line[3:]) for line in _read("README.md").splitlines()
                if line.startswith("## ") or line.startswith("### ")}
    missing = []
    for page in sorted((REPO / "docs").rglob("*.md")):
        text = page.read_text(encoding="utf-8")
        for target, anchor in re.findall(r"\]\(([./]*README\.md)#([\w-]+)\)", text):
            if (page.parent / target).resolve() == (REPO / "README.md").resolve() \
                    and anchor not in headings:
                missing.append(f"{page.relative_to(REPO)}: #{anchor}")
    assert not missing, missing


def test_no_page_pins_an_older_hex_beside_this_gpuwm():
    pins = re.findall(r"woof hex(?:\[\w+\])?==([\d.]+)", _read("docs/amd-backend.md"))
    assert pins == []


def test_the_install_page_says_pip_brings_rw_wps():
    page = _read("docs/install.md")
    assert "does not yet publish a community package" not in page
    assert 'rw-wps = "woof.source_cli:main"' in _read("pyproject.toml")
