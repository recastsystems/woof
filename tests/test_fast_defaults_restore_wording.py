"""The restored default path is stated in one form: every history variable word-identical.

3.0.13's CHANGELOG says ``WOOF_FAST_DEFAULTS=0`` restores the 3.0.12 default path with "every history
variable is word-identical to 3.0.12's (the files differ in the `GPUWM_VERSION` attribute)".  The README
and docs/regional-fast.md said "byte-identical" for the same state, which the files are not: their global
attributes differ.  This holds the user pages to the CHANGELOG's form.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _flat(path: str) -> str:
    return re.sub(r"\s+", " ", (REPO / path).read_text(encoding="utf-8"))


def test_readme_states_the_restored_path_word_identical():
    text = _flat("README.md")
    assert ("`WOOF_FAST_DEFAULTS=0` restores the 3.0.12 default path: every history variable "
            "word-identical, the files differing in the `GPUWM_VERSION` attribute") in text


def test_regional_fast_page_states_the_restored_path_word_identical():
    text = _flat("docs/regional-fast.md")
    assert "byte-identical" not in text
    assert ("With all of them off (`WOOF_FAST_DEFAULTS=0` and none set) every history variable of a "
            "forecast is word-identical to one without them.") in text
    assert ("Every history variable of that run is word-identical to 3.0.12's default run "
            "(the files differ in the `GPUWM_VERSION` attribute).") in text


def test_changelog_3013_carries_the_form_the_pages_follow():
    text = _flat("CHANGELOG.md")
    assert ("`WOOF_FAST_DEFAULTS=0` restores the 3.0.12 default path: every history variable is "
            "word-identical to 3.0.12's (the files differ in the `GPUWM_VERSION` attribute)") in text
