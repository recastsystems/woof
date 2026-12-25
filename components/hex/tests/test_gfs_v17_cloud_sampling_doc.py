"""The cloud form gpuwm 3.1.0 offers for GFS v17's radiation is named on hex's own page.

THE BREAKAGE THIS PREVENTS (0.7.15 audit): gpuwm 3.1.0 corrects how NOAA's code samples fractional cloud for RRTMGP
(a layer of 50% cloud under cloud at overlap 0.5 radiated cloudy on 75% of the g-points, with the grid-mean water) under
``WOOF_GFS_RRTMGP_W30=1``, and a hex receipt records the word, but no hex page said the switch exists, what it changes
or that strict numerics refuses it, so a hex user of the default globe could not find or judge it.
"""
from pathlib import Path

from woof.hex import turbo_controls

ROOT = Path(__file__).resolve().parents[1]
WORD = "WOOF_GFS_RRTMGP_W30"


def _page():
    return " ".join((ROOT / "docs" / "gfs-v17.md").read_text(encoding="utf-8").split())


def test_the_guide_says_what_the_switch_changes_and_where_it_stops():
    page = _page()
    head = "### Cloud in the radiation at each layer's own fraction (experimental, off by default)"
    assert head in page
    section = page[page.index(head):page.index("### Time per forecast hour")]
    assert f"`{WORD}=1` (WOOF 1.2.12 and later)" in section
    assert "cloudy on 75% of the g-points" in section and "grid-mean water" in section
    assert "refuses it under `--numerics strict`" in section
    assert f"`{WORD}=0` or unset keeps NOAA's sampling" in section


def test_the_receipt_records_the_word_the_guide_names():
    assert turbo_controls.speed_switches_in_force({WORD: "1"}) == {WORD: "1"}
