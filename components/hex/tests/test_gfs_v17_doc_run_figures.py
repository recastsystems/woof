"""The gfs_v17 speed, memory, comparison and cost figures in the shipped text are the runs' own readings.

THE BREAKAGE THIS PREVENTS (hex 0.7.0 audit, 2 Dec 2026): the guide, README, suite page and CHANGELOG printed 6.81 s a
forecast hour (ten times a mean step; the run's hours 2 to 6 read 6.82 to 7.07 s), a 'steady' 37,291 MiB that the
card held for one second, 17.8 s and a 72,687 MiB 'steady' figure for the 127-level day with no statistic named, 7.88 s
for a fresh install whose receipt reads 0.806 s a step, a top-layer series no kept output holds, derivative costs from
other variants than the ones measured, and 'every file the same, byte for byte' for hrrrv5, whose four files all
differ while its 626 variables are equal.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = ("docs/gfs-v17.md", "docs/physics-suites.md", "README.md", "CHANGELOG.md")


def _flat(name: str) -> str:
    return " ".join((ROOT / name).read_text(encoding="utf-8").split())


def test_withdrawn_figures_are_gone_from_every_page():
    for name in PAGES:
        text = _flat(name)
        for figure in ("6.81 s", "37,291", "72,687", "17.8 s a forecast hour", "7.88 s", "791.8", "806.9",
                       "23.5x with 1.4 GB", "45.5x; 1.7 GB", "4.2x; 0.74 GB", "1.9x / 14.5x"):
            # A whole figure, not the tail of a longer number: the compiled-reverse line's "17.88 s" (120 km
            # backward, 0.7.6) is not the withdrawn "7.88 s".
            assert not re.search(r"(?<![\d.])" + re.escape(figure), text), (name, figure)


def test_each_timed_row_names_its_statistic_and_range():
    text = _flat("docs/gfs-v17.md")
    assert "the median of the run's hourly integration times from the second hour on, with their range" in text
    assert "| 40,923 MiB | 6.94 s, 6.82 to 7.07 s (189.0 s) |" in text
    assert "| 84,199 MiB | 17.87 s, 17.63 to 18.14 s (185.6 s) |" in text
    assert "0.806 s a step on average over steps 2 to 60" not in text  # shared-card run
    assert "woof hex 714dbf21f with woof c291d215e8" in text


def test_the_tempo_comparison_names_its_four_cases():
    text = _flat("docs/gfs-v17.md")
    assert ("2,247,352 values (16 fields) bitwise in each of four cases, model steps of 360 s (one TEMPO call of "
            "360 s), 150 s (one call of 300 s), 720 s (two calls of 360 s) and 600 s (two calls of 300 s)") in text


def test_the_identity_sentence_says_what_matched():
    text = _flat("CHANGELOG.md")
    assert "every file is the same, byte for byte, on `gfs_v17`, `hrrrv5` and `tempo_edmf`" not in text
    assert "(14 of 14 and 3 of 3 files)" in text
    assert "626 of 626 variables in its 4 files" in text and "none of its 4 files is the same byte for byte" in text
