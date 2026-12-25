"""The install page installs WOOF-ArWen, the released Apache-2.0 package, and states the measured sizes.

The breakage it prevents (items 56 and 65 of 20 Dec 2026): docs/install.md, where SETUP.md and the
changelog send readers, opened "# Install and verify RW-WPS", said "RW-WPS does not yet publish a
community package" and that "the project owner must select a repository license"; FIRST-LIGHT.md
promised a ~150 MB download where pip downloads 1.75 GB for `recast-woof[all-cu13]` on Linux.
"""
from __future__ import annotations

import tomllib
from pathlib import Path
import pytest

pytestmark = pytest.mark.skip(reason="(WOOF) the install page of WOOF is docs/install.md, with its own test")

REPO = Path(__file__).resolve().parents[1]


def _read(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


def test_the_install_page_is_the_arwen_install_page():
    text = _read("docs/install.md")
    assert text.startswith("# Install WOOF-ArWen (woof)\n")
    assert "does not yet publish a community package" not in text
    assert "Apache-2.0" in text
    version = tomllib.loads(_read("pyproject.toml"))["project"]["version"]
    assert f"'recast-woof[all-cu13]=={version}'" in text, "the install line must name the release (SETUP.md says why)"
    assert "1.75 GB" in text and "2.24 GB" in text


def test_no_install_page_says_the_licence_is_still_to_be_chosen():
    for rel in ("docs/install.md", "docs/dev/rw-wps-sealed-archives.md", "docs/public/SETUP.md", "README.md"):
        assert "must select a repository license" not in _read(rel), rel


def test_first_light_no_longer_promises_a_150_mb_install():
    text = _read("docs/public/FIRST-LIGHT.md")
    assert "downloads ~150 MB" not in text
    assert "1.75 GB" in text
