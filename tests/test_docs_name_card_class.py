"""Prose that ships names a card by its memory class and compute capability, never by its model name.

Breakage this prevents: the adjoint guides, the README and the GFS v17 pages of the 3.0.8 candidate named card
models in about 55 prose lines ("an RTX 4090", "one NVIDIA RTX PRO 6000 Blackwell Server Edition"), which say
nothing a reader can match to their own card and are not how the release states what a result was measured on.
A recorded measurement field (the ``card`` fields of REACH.json and the receipts) and device-detection code keep the
device strings they need; this reads prose only: the README, the newest CHANGELOG section, and the pages this
release added or ships for the first time.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Pages whose prose this release wrote or ships for the first time.
PAGES = (
    "README.md",
    "docs/ad.md",
    "docs/ad-torch.md",
    "docs/adjoint.md",
    "docs/adjoint-exact-against-held.md",
    "docs/adjoint-five-tests.md",
    "docs/adjoint-linear-window.md",
    "docs/arwen-plus.md",
    "docs/gfs-v17.md",
    "docs/samf-ccpp.md",
)

CARD_MODEL = re.compile(
    r"\bRTX\b|GeForce|Quadro|\bTesla\b|\bTitan\b"
    r"|\b(?:A100|A10G|H100|H200|B200|B300|GB200|GH200|L40S|V100|MI250X?|MI300X?)\b"
    r"|(?<![\d,.])(?:3090|4080|4090|5070|5080|5090)(?![\d,.])")


def _newest_changelog_section() -> str:
    text = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    starts = [match.start() for match in re.finditer(r"(?m)^## ", text)]
    return text[starts[0]:starts[1]]


def _hits(name: str, text: str) -> list[str]:
    return [f"{name}:{number}: {line.strip()[:120]}" for number, line in enumerate(text.splitlines(), 1)
            if CARD_MODEL.search(line)]


@pytest.mark.parametrize("page", PAGES)
def test_the_page_names_cards_by_class(page: str) -> None:
    path = REPO_ROOT / page
    if not path.is_file():
        pytest.skip(f"{page} is not in this tree")
    hits = _hits(page, path.read_text(encoding="utf-8"))
    assert not hits, "name the card by memory class and compute capability:\n  " + "\n  ".join(hits)


def test_the_release_notes_name_cards_by_class() -> None:
    if not (REPO_ROOT / "CHANGELOG.md").is_file():
        pytest.skip("CHANGELOG.md is not in this tree")
    hits = _hits("CHANGELOG.md (newest section)", _newest_changelog_section())
    assert not hits, "name the card by memory class and compute capability:\n  " + "\n  ".join(hits)


def test_the_pattern_sees_the_names_it_is_for() -> None:
    for line in ("on an RTX 4090 (sm_89)", "one NVIDIA RTX PRO 6000 Blackwell Server Edition", "an H100",
                 "the 5090 card", "a 192 GB MI300X"):
        assert CARD_MODEL.search(line), line
    # Level counts (T127 L40) and the five tests' names (T1 to T5) are not cards.
    for line in ("a 24 GB card of compute capability 8.9", "1,024,090 columns", "sm_120", "T127 L40", "T4", "14090 s"):
        assert not CARD_MODEL.search(line), line
