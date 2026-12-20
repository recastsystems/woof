"""The CHANGELOG and the manual state the same multi-host speed, with its scope.

THE BREAKAGE THIS PREVENTS (the 0.7.6 candidate, 8 Dec 2026): the CHANGELOG said "No speed is claimed for several
hosts" while the manual's ranks-on-several-hosts section gave a timing table (2.49 s a step on 16 ranks over two
machines against 4.9 on 8 ranks of one), so a citation of either line contradicted the other, and the table named
neither the build it was measured on nor that it was not run again on this release.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANUAL = ROOT / "docs" / "manual" / "12-same-host-ranks.md"
CHANGELOG = ROOT / "CHANGELOG.md"
NONE_CLAIMED = re.compile(r"no speed is claimed for several hosts", re.IGNORECASE)


def _this_release_section():
    """The newest release entry that states the multi-host speed (0.7.6 stated it; a later entry restates it only when
    it measures it again)."""
    text = CHANGELOG.read_text(encoding="utf-8")
    start = text.index("\n## ") + 1
    while start > 0:
        end = text.find("\n## ", start)
        section = text[start:end if end >= 0 else len(text)]
        if "median of steps 2-120" in " ".join(section.split()):
            return section
        start = end + 1 if end >= 0 else 0
    raise AssertionError("no CHANGELOG entry states the multi-host speed the manual gives")


def _manual_table_row(label):
    for line in MANUAL.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 3 and cells[0] == label:
            return cells[1], cells[2]
    raise AssertionError(f"the manual's multi-host table has no row {label!r}")


def test_no_shipped_text_says_no_multihost_speed_is_claimed_beside_a_timing_table():
    hits = [f"{path.relative_to(ROOT)}:{n}" for path in (CHANGELOG, MANUAL)
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
            if NONE_CLAIMED.search(line)]
    assert hits == []


def test_the_release_entry_states_the_manual_figures_with_their_scope():
    section = _this_release_section()
    flat = " ".join(section.split())
    for label in ("seconds per step, median of steps 2-120", "seconds per step, mean of steps 2-120"):
        sixteen, eight = _manual_table_row(label)
        assert f"{sixteen}" in flat and f"{eight}" in flat, (label, sixteen, eight)
    for scope in ("26 Nov 2026", "0.7.0 candidate", "not run again on 0.7.6", "x1.2621442", "127 levels",
                  "`tempo_edmf`", "fast numerics", "median of steps 2-120"):
        assert scope in flat, scope


def test_the_manual_names_the_build_and_that_it_was_not_rerun():
    flat = " ".join(MANUAL.read_text(encoding="utf-8").split())
    for scope in ("26 Nov 2026", "0.7.0 candidate", "not run again on any later release, 0.7.6 included",
                  "Each run was done once"):
        assert scope in flat, scope
