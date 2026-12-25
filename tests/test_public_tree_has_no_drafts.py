"""No page the public repository carries reads as an unsent draft or an internal goal note.

RELEASE-EXCLUDE.txt drops such pages. This walks every page the public export keeps and fails one
that still reads as such a text, so it is caught before the release.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Phrases only an unsent outward text or an internal instruction carries.  A pre-registered
#: analysis that records its approval ("AWAITING OWNER APPROVAL ... Approval recorded") is a
#: record, not a draft, and none of these match it.
DRAFT_PHRASES = (
    re.compile(r"(?i)\bannouncement draft\b"),
    re.compile(r"(?i)\bfor the maintainer to adapt\b"),
    re.compile(r"(?i)\bdo not publish, tag or release\b"),
    re.compile(r"(?i)\badjust to taste\b"),
)


def _public_pages() -> list[str]:
    exclude = REPO_ROOT / "RELEASE-EXCLUDE.txt"
    if not exclude.is_file():
        # A public snapshot: everything here is what the export kept.
        rules: list[str] = []
    else:
        from tools.release_exclusions import read_exclusions
        rules = read_exclusions(REPO_ROOT)
    from tools.release_exclusions import matches
    pages = []
    for path in sorted((REPO_ROOT / "docs").rglob("*.md")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if "/vendor/" in f"/{rel}/" or matches(rel, rules):
            continue
        pages.append(rel)
    return pages


def test_no_public_page_reads_as_an_unsent_draft() -> None:
    pages = _public_pages()
    assert pages, "no docs/ page found to walk"
    found = []
    for rel in pages:
        text = (REPO_ROOT / rel).read_text(encoding="utf-8", errors="replace")
        for number, line in enumerate(text.splitlines(), start=1):
            if any(phrase.search(line) for phrase in DRAFT_PHRASES):
                found.append(f"{rel}:{number}: {line.strip()[:120]}")
    assert not found, ("pages the public repository carries read as unsent drafts or internal "
                       "notes; add them to RELEASE-EXCLUDE.txt or rewrite them:\n" + "\n".join(found))


@pytest.mark.parametrize("rel", ["docs/public/ANNOUNCEMENT-DRAFT.md",
                                 "docs/dev/2.7-research-workspaces-goal.md"])
def test_the_two_drafts_found_at_v3019_stay_off_the_public_repository(rel: str) -> None:
    if not (REPO_ROOT / "RELEASE-EXCLUDE.txt").is_file():
        assert not (REPO_ROOT / rel).exists(), f"{rel} is in this public tree"
        return
    from tools.release_exclusions import matches, read_exclusions
    assert matches(rel, read_exclusions(REPO_ROOT)), f"RELEASE-EXCLUDE.txt keeps {rel} in the public tree"
