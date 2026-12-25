"""Item 34: the README front page names the release it ships with.

3.0.20's README opened its news with "## New in 3.0.14": six releases of
changes were invisible on the PyPI and GitHub front page.  The news is now
one "What is new" section linking this release's changelog and notes;
this holds those links, and any "New in" heading, to pyproject's version.
"""
from __future__ import annotations

import re
import tomllib
from pathlib import Path
import pytest

pytestmark = pytest.mark.skip(reason="(WOOF) WOOF's README is its own; the news stands in CHANGELOG.md")

REPO = Path(__file__).resolve().parents[1]


def test_the_readme_news_is_this_release():
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    version = project["project"]["version"]
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    news = re.search(r"^## What is new\n(.*?)^## ", readme, re.S | re.M)
    assert news, "README has no What is new section"
    tags = re.findall(r"/(?:blob|tag)/v(\d+\.\d+\.\d+)", news.group(1))
    assert tags and set(tags) == {version}, tags
    for heading in re.findall(r"^#+ New in (\S+)", readme, re.M):
        assert heading == version, heading
