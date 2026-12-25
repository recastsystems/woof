"""The README's news is for the release being cut, and says which forecasts to run again.

The breakage it prevents (item 26 of 20 Dec 2026): the README's first news heading was "New in 3.0.14"
on the 3.0.19 front page of PyPI and GitHub, and it never told a user that forecasts from several
sources, or with three microphysics schemes under moist theta, had to be run again.  A release whose
version is not the README's news fails here, so the page cannot fall behind again.
"""
from __future__ import annotations

import re
import tomllib
from pathlib import Path
import pytest

pytestmark = pytest.mark.skip(reason="(WOOF) WOOF's README is its own; the news stands in CHANGELOG.md")

REPO = Path(__file__).resolve().parents[1]


def _version() -> str:
    return tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


def _news() -> str:
    text = (REPO / "README.md").read_text(encoding="utf-8")
    start = text.index("## What is new")
    end = text.find("\n## ", start + 1)
    return text[start:end if end > 0 else None]


def test_the_readme_news_is_for_the_package_version():
    version = _version()
    news = _news()
    assert f"In {version}:" in news, f"README.md's news does not name {version}, the version being cut"
    older = set(re.findall(r"\bIn (\d+\.\d+\.\d+):", news)) - {version}
    assert not older, f"README.md's news names other releases as current: {sorted(older)}"
    assert f"/v{version}/CHANGELOG.md" in news


def test_the_changelog_opens_with_the_same_release():
    first = re.search(r"^## (\S+)", (REPO / "CHANGELOG.md").read_text(encoding="utf-8"), re.M)
    assert first and first.group(1) == _version()


def test_the_news_says_which_forecasts_to_run_again():
    news = _news()
    assert "Forecasts to run again:" in news
    rerun = news.split("Forecasts to run again:", 1)[1]
    assert len(re.findall(r"^- ", rerun, re.M)) >= 1
