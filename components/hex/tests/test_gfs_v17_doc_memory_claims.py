"""The gfs_v17 memory figures in the docs are the runs' own whole-card readings, each under the step it ran at.

THE BREAKAGE THIS PREVENTS (hex 0.7.0 claim trace, 2 Dec 2026): the table defines "card peak" as nvidia-smi's whole
card once a second, but printed 29,116 MiB for the 120 km 127-level day (the pool lease's reading; the run's own series
peaks at 29,146 MiB); its 60 km binary32 row, labelled 360 s, took its 30,548 MiB top from a 6 h run at 150 s steps
and counted a run that ended with exit status 2; and the ocean bullet quoted a 77.4 GiB peak no retained run shows.
"""
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"


def _flat(name: str) -> str:
    return " ".join((DOCS / name).read_text(encoding="utf-8").split())


def test_the_shape_table_prints_whole_card_peaks_under_their_own_step():
    text = _flat("gfs-v17.md")
    assert "no non-finite value | 29,146 MiB |" in text and "29,116" not in text
    assert "| 60 km x1.163842, 55 levels, 360 s | binary32 | one 32 GB card | 3 h; 1.5 h resumed" in text
    assert "(three runs) | 26,668 to 29,922 MiB |" in text
    assert "| 60 km x1.163842, 55 levels, 150 s | binary32 | one 32 GB card | 6 h: 144 steps | 30,548 MiB |" in text
    assert "26,644 to 30,548" not in text


def test_the_ocean_bullet_states_only_a_retained_run():
    text = _flat("gfs-v17.md")
    assert "77.4 GiB" not in text
    assert "ran 6 h on one 32 GB card, 27,074 MiB at its peak" in text


def test_the_suite_page_agrees():
    text = _flat("physics-suites.md")
    assert "120 km at 127 levels 29,146 MiB" in text and "29,116" not in text
    assert "two 24 h runs held 28,262 and 28,306 MiB" in text and "two 24 h runs held 28,262 and 28,306 MiB" in _flat("gfs-v17.md")
