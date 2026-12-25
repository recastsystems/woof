"""The scientific manual says which build its numbers are from, and makes no claim the release has outgrown.

The breakage it prevents (item 449 of 20 Dec 2026): the 3.0.20 manual said the MPAS-class core was future
work and "None of it ships in 2.5.0" while woof hex ships it; it told readers v2.4.1 was "the published"
release; and it gave source counts ("29 of 102") that no command printed.  Its measurements keep their
build; its claims about what ships now point to the pages and commands that are current.
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANUAL = REPO / "docs" / "manual"


def _text(name: str) -> str:
    return (MANUAL / name).read_text(encoding="utf-8")


def test_no_stale_release_claims():
    stale = ("None of it ships in 2.5.0", "29 of 102", "The published v2.4.1",
             "the other 72 runnable rows", "(written against engine 2.5)")
    for page in sorted(MANUAL.glob("*.md")):
        text = page.read_text(encoding="utf-8")
        for phrase in stale:
            assert phrase not in text, (page.name, phrase)


def test_the_mpas_core_is_said_to_ship_as_gpuwm_hex():
    text = _text("09-limits-and-roadmap.md")
    section = text[text.index("**An MPAS-class core"):]
    assert "This has shipped" in section[:300] and "woof hex" in section[:300]


def test_the_links_that_replace_the_old_numbers_resolve():
    for name in ("index.md", "08-operational-envelope.md", "09-limits-and-roadmap.md"):
        text = _text(name)
        for target in ("../benchmarks.md", "../public/HARDWARE.md", "../public/WITH-GPUWM-HEX.md",
                       "../../README.md", "../public/PHYSICS.md"):
            if f"({target})" in text:
                assert (MANUAL / target).resolve().is_file(), (name, target)
