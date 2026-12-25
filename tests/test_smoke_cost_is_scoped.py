"""What the smoke switch costs is said with the release it was measured on, and nothing is promised.

The breakage it prevents (item 182 of 20 Dec 2026): the 3.0.20 help for --smoke, every smoke run's
receipt and two guides said "it currently costs ~11x per step" from a 2.9.4 measurement, and promised
a 15-minute history subset stream "next release", many releases on.  The figure now carries its
version and its two step times (fold f1a3e8609b), and no page promises a release.
"""
from __future__ import annotations

import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PAGES = ("docs/public/SMOKE-AND-AIR-QUALITY.md", "docs/public/REGION-RECIPES.md")
RECIPES = ("configs/recipes/hrrr_v4_gsd41.toml", "woof/data/recipes/hrrr_v4_gsd41.toml")


def test_the_flag_help_and_the_receipt_name_the_release_of_the_measurement():
    from woof.smoke_execution import SMOKE_FLAG_HELP
    from woof.smoke_receipts import DEFAULT_OFF_LINE

    for text in (SMOKE_FLAG_HELP, DEFAULT_OFF_LINE):
        assert "2.9.4" in text and "3.50 s" in text and "0.295 s" in text, text
        assert "currently costs" not in text and "costs about 11x" not in text, text
        assert "next release" not in text, text
    # `woof go --smoke` prints the part after the first "; ".
    assert "2.9.4" in SMOKE_FLAG_HELP.split("; ", 1)[1]


def test_the_recipes_carry_the_receipt_line_verbatim():
    from woof.smoke_receipts import DEFAULT_OFF_LINE

    for path in RECIPES:
        shared = tomllib.loads((REPO / path).read_text(encoding="utf-8"))["shared"]
        assert shared["smoke_off_reason"] == DEFAULT_OFF_LINE, path


def test_no_smoke_page_promises_a_next_release():
    for page in PAGES:
        text = (REPO / page).read_text(encoding="utf-8")
        assert "next release" not in text, page
        assert "currently costs ~11x" not in text, page
